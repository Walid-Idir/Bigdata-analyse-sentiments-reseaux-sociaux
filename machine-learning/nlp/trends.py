"""Analyse des tendances : extraction des top hashtags, mots-clés et bigrammes.

Lit : `lakehouse/ml/social_posts_scored`
Écrit : `lakehouse/ml/trending_keywords` (Delta Lake, partitionné par `created_date`)
Permet au Dashboard BI (Membre 3) d'afficher le Top 10 des sujets populaires
ainsi que leur perception (positif / neutre / négatif / score moyen).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from typing import Any, Iterable

from config.logging_config import get_logger
from config.ml_config import MLConfig, SENTIMENT_POLARITY_SCORE, get_config
from config.spark_session import create_spark_session
from nlp.preprocessing import (
    MULTILINGUAL_STOPWORDS,
    extract_hashtags,
    filter_tokens,
    normalize_text_for_nlp,
)

logger = get_logger(__name__)


def compute_trends_python(
    scored_rows: Iterable[dict[str, Any]],
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Calcule les top hashtags et mots-clés par date (implémentation Python pure testable)."""
    buckets: dict[tuple[str, str, str], dict[str, Any]] = {}

    for row in scored_rows:
        date_str = str(row.get("created_date", "unknown"))
        sentiment = str(row.get("sentiment", "neutral")).lower()
        polarity = SENTIMENT_POLARITY_SCORE.get(sentiment, 0.0)
        text = str(row.get("text", ""))

        hashtags = row.get("hashtags") or extract_hashtags(text)
        terms: list[tuple[str, str]] = [("hashtag", h.lower()) for h in hashtags]

        tokens = filter_tokens(normalize_text_for_nlp(text).split(), min_length=3)
        terms.extend(("keyword", tok) for tok in tokens)

        # Déduplication par publication pour compter le nombre de posts mentionnant le terme
        for term_type, term in set(terms):
            key = (date_str, term_type, term)
            if key not in buckets:
                buckets[key] = {
                    "created_date": date_str,
                    "term_type": term_type,
                    "term": term,
                    "mention_count": 0,
                    "positive_count": 0,
                    "neutral_count": 0,
                    "negative_count": 0,
                    "polarity_sum": 0.0,
                }
            b = buckets[key]
            b["mention_count"] += 1
            if sentiment in ("positive", "neutral", "negative"):
                b[f"{sentiment}_count"] += 1
            b["polarity_sum"] += polarity

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in buckets.values():
        avg_score = round(item["polarity_sum"] / max(1, item["mention_count"]), 4)
        grouped[(item["created_date"], item["term_type"])].append(
            {
                "created_date": item["created_date"],
                "term_type": item["term_type"],
                "term": item["term"],
                "mention_count": item["mention_count"],
                "positive_count": item["positive_count"],
                "neutral_count": item["neutral_count"],
                "negative_count": item["negative_count"],
                "avg_sentiment_score": avg_score,
            }
        )

    results: list[dict[str, Any]] = []
    for entries in grouped.values():
        entries.sort(key=lambda x: (-x["mention_count"], x["term"]))
        for rank, entry in enumerate(entries[:top_n], start=1):
            entry["rank"] = rank
            results.append(entry)

    results.sort(key=lambda x: (x["created_date"], x["term_type"], x["rank"]))
    return results


def top_terms_from_texts(texts: Iterable[str], top_n: int = 5) -> list[str]:
    """Retourne les `top_n` termes les plus fréquents (utile pour expliquer un pic négatif)."""
    counter: Counter[str] = Counter()
    for text in texts:
        hashtags = extract_hashtags(text)
        tokens = filter_tokens(normalize_text_for_nlp(text).split(), min_length=3)
        for item in set(hashtags + tokens):
            counter[item] += 1
    return [term for term, _ in counter.most_common(top_n)]


def extract_trends_spark(
    config: MLConfig,
    scored_path: str | None = None,
    output_path: str | None = None,
    input_format: str = "delta",
    output_format: str = "delta",
    top_n: int = 10,
) -> dict[str, Any]:
    """Extrait les tendances (hashtags, mots-clés, bigrammes) depuis `social_posts_scored`."""
    from pyspark.ml.feature import NGram, RegexTokenizer, StopWordsRemover
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    use_delta = input_format == "delta" or output_format == "delta"
    spark = create_spark_session(config=config, enable_delta=use_delta)

    resolved_input = scored_path or config.scored_output_path
    resolved_output = output_path or config.trends_output_path

    if input_format == "delta":
        df = spark.read.format("delta").load(resolved_input)
    elif input_format == "parquet":
        df = spark.read.parquet(resolved_input)
    else:
        df = spark.read.option("header", "true").csv(resolved_input)

    base_df = df.select(
        "post_id",
        "created_date",
        F.coalesce(F.col("source"), F.lit("unknown")).alias("source"),
        F.coalesce(F.col("language"), F.lit("unknown")).alias("language"),
        F.lower(F.coalesce(F.col("text"), F.lit(""))).alias("clean_text"),
        F.coalesce(F.col("sentiment"), F.lit("neutral")).alias("sentiment"),
        F.coalesce(F.col("sentiment_polarity").cast("double"), F.lit(0.0)).alias("polarity"),
        F.expr(
            "transform(regexp_extract_all(lower(coalesce(text, '')), '#([A-Za-zÀ-ÖØ-öø-ÿ0-9_]{2,})', 1), x -> x)"
        ).alias("extracted_hashtags"),
    )

    tokenizer = RegexTokenizer(
        inputCol="clean_text",
        outputCol="raw_tokens",
        pattern=r"[^a-zàâäéèêëîïôöùûüç]+",
        minTokenLength=3,
        toLowercase=True,
    )
    remover = StopWordsRemover(
        inputCol="raw_tokens",
        outputCol="keywords",
        stopWords=MULTILINGUAL_STOPWORDS,
        caseSensitive=False,
    )
    ngram = NGram(n=2, inputCol="keywords", outputCol="bigrams")

    tokenized_df = ngram.transform(remover.transform(tokenizer.transform(base_df)))

    def _aggregate_term_col(col_name: str, term_type: str):
        exploded = (
            tokenized_df.select(
                "post_id",
                "created_date",
                "source",
                "language",
                "sentiment",
                "polarity",
                F.explode(F.array_distinct(F.col(col_name))).alias("term"),
            )
            .filter(F.col("term").isNotNull() & (F.trim(F.col("term")) != ""))
        )
        agg = exploded.groupBy("created_date", "source", "language", "term").agg(
            F.countDistinct("post_id").alias("mention_count"),
            F.sum(F.when(F.col("sentiment") == "positive", 1).otherwise(0)).alias("positive_count"),
            F.sum(F.when(F.col("sentiment") == "neutral", 1).otherwise(0)).alias("neutral_count"),
            F.sum(F.when(F.col("sentiment") == "negative", 1).otherwise(0)).alias("negative_count"),
            F.round(F.avg("polarity"), 4).alias("avg_sentiment_score"),
        )
        return agg.withColumn("term_type", F.lit(term_type))

    hashtags_agg = _aggregate_term_col("extracted_hashtags", "hashtag")
    keywords_agg = _aggregate_term_col("keywords", "keyword")
    bigrams_agg = _aggregate_term_col("bigrams", "bigram")

    combined = hashtags_agg.unionByName(keywords_agg).unionByName(bigrams_agg)

    window_spec = Window.partitionBy("created_date", "source", "language", "term_type").orderBy(
        F.col("mention_count").desc(), F.col("term").asc()
    )
    ranked_df = (
        combined.withColumn("rank", F.row_number().over(window_spec))
        .filter(F.col("rank") <= top_n)
        .withColumn("computed_at", F.current_timestamp())
        .select(
            "created_date",
            "source",
            "language",
            "term_type",
            "term",
            "mention_count",
            "positive_count",
            "neutral_count",
            "negative_count",
            "avg_sentiment_score",
            "rank",
            "computed_at",
        )
    )

    ranked_df.cache()
    total_rows = ranked_df.count()

    if output_format == "delta":
        ranked_df.write.format("delta").mode("overwrite").partitionBy("created_date").save(
            resolved_output
        )
    elif output_format == "parquet":
        ranked_df.write.mode("overwrite").partitionBy("created_date").parquet(resolved_output)
    else:
        ranked_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(resolved_output)

    summary = {
        "trends_rows": total_rows,
        "output_path": resolved_output,
        "output_format": output_format,
        "top_n": top_n,
    }
    logger.info("Extraction des tendances terminée", extra=summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extrait les mots-clés et hashtags populaires.")
    parser.add_argument("--input-path", type=str, default=None)
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument("--input-format", choices=["delta", "parquet", "csv"], default="delta")
    parser.add_argument("--output-format", choices=["delta", "parquet", "csv"], default="delta")
    parser.add_argument("--top-n", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config()
    summary = extract_trends_spark(
        config=cfg,
        scored_path=args.input_path,
        output_path=args.output_path,
        input_format=args.input_format,
        output_format=args.output_format,
        top_n=args.top_n,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

