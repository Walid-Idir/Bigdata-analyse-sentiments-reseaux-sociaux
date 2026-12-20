"""Pipeline NLP multilingue (FR / EN) pour Spark MLlib.

Étapes réalisées :
1. Pré-nettoyage spécifique NLP (mentions `@user`, URLs résiduelles, minuscules,
   normalisation espaces, conservation des caractères accentués français).
2. Extraction des hashtags (`hashtags`) pour l'analyse des tendances.
3. Tokenization (`RegexTokenizer`).
4. Filtrage des stop-words FR/EN EN CONSERVANT les mots de négation
   (`pas`, `ne`, `jamais`, `sans`, `not`, `no`, `never`, etc.) cruciaux pour le sentiment.
5. Construction optionnelle de bigrammes (`NGram(n=2)`) + fusion unigrammes/bigrammes.
6. Vectorisation TF-IDF (`CountVectorizer` + `IDF`) permettant l'interprétabilité du vocabulaire.
"""

from __future__ import annotations

import re
from typing import Iterable

# Stop-words FR/EN sélectionnés : les négations sont volontairement EXCLUES
# car elles inversent la polarité d'un avis ("pas bon", "not great", "never again").
NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "nor",
        "never",
        "none",
        "nothing",
        "without",
        "barely",
        "hardly",
        "ne",
        "pas",
        "plus",
        "jamais",
        "rien",
        "aucun",
        "aucune",
        "sans",
        "non",
        "ni",
    }
)

MULTILINGUAL_STOPWORDS: list[str] = sorted(
    (
        {
            # Français (articles, pronoms, prépositions, auxiliaires neutres)
            "le", "la", "les", "un", "une", "des", "du", "de", "d", "l",
            "et", "ou", "mais", "donc", "or", "car", "que", "qui", "quoi",
            "dont", "où", "ce", "cet", "cette", "ces", "ça", "cela", "ceci",
            "je", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles",
            "me", "te", "se", "moi", "toi", "lui", "leur", "leurs", "mon", "ma",
            "mes", "ton", "ta", "tes", "son", "sa", "ses", "notre", "nos", "votre", "vos",
            "dans", "sur", "sous", "par", "pour", "avec", "chez", "vers", "entre",
            "en", "au", "aux", "est", "sont", "été", "être", "avoir", "ai", "as", "a",
            "avons", "avez", "ont", "avait", "était", "suis", "es", "sommes", "êtes",
            "très", "trop", "bien", "aussi", "tout", "tous", "toute", "toutes",
            "même", "déjà", "encore", "alors", "quand", "comme", "après", "avant",
            "depuis", "pendant", "ici", "là", "plusieurs", "autre", "autres",
            "fait", "faire", "peut", "c", "j", "m", "n", "s", "t", "y", "qu",
            # Anglais
            "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
            "at", "by", "for", "with", "about", "against", "between", "into",
            "through", "during", "before", "after", "above", "below", "to", "from",
            "up", "down", "in", "out", "on", "off", "over", "under", "again",
            "further", "once", "here", "there", "where", "why", "how", "all", "any",
            "both", "each", "few", "more", "most", "other", "some", "such", "only",
            "own", "same", "so", "than", "too", "very", "s", "t", "can", "will",
            "just", "should", "now", "i", "me", "my", "myself", "we", "our", "ours",
            "you", "your", "yours", "he", "him", "his", "she", "her", "hers", "it",
            "its", "they", "them", "their", "theirs", "what", "which", "who", "whom",
            "this", "that", "these", "those", "am", "is", "are", "was", "were", "be",
            "been", "being", "have", "has", "had", "having", "do", "does", "did",
            "doing", "of", "as", "until", "while", "rt", "amp", "via",
        }
        - NEGATION_WORDS
    )
)

_HASHTAG_RE = re.compile(r"#([A-Za-zÀ-ÖØ-öø-ÿ0-9_]{2,})")
_MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")


def extract_hashtags(text: str) -> list[str]:
    """Extrait les hashtags en minuscules (sans `#`) depuis un texte brut."""
    if not text:
        return []
    return [match.lower() for match in _HASHTAG_RE.findall(text)]


def normalize_text_for_nlp(text: str) -> str:
    """Version Python pure du nettoyage NLP (utile pour tests unitaires et préparation)."""
    if not text:
        return ""
    cleaned = _HTML_RE.sub(" ", text)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _MENTION_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("#", " ")
    cleaned = cleaned.lower()
    cleaned = re.sub(r"[^\w\sàâäéèêëîïôöùûüç'-]", " ", cleaned)
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def filter_tokens(tokens: Iterable[str], min_length: int = 2) -> list[str]:
    """Filtre les tokens courts et stop-words tout en préservant les négations."""
    stopwords = set(MULTILINGUAL_STOPWORDS)
    result: list[str] = []
    for token in tokens:
        tok = token.strip().lower()
        if len(tok) < min_length and tok not in NEGATION_WORDS:
            continue
        if tok in stopwords:
            continue
        if tok.isdigit():
            continue
        result.append(tok)
    return result


def prepare_text_dataframe(df, input_col: str = "text", output_col: str = "nlp_text"):
    """Enrichit un DataFrame Spark avec `hashtags` et une colonne texte prête pour `RegexTokenizer`."""
    from pyspark.sql import functions as F

    cleaned = F.lower(F.coalesce(F.col(input_col).cast("string"), F.lit("")))
    # Supprimer balises HTML, URLs résiduelles et mentions @user
    cleaned = F.regexp_replace(cleaned, r"<[^>]+>", " ")
    cleaned = F.regexp_replace(cleaned, r"https?://\S+|www\.\S+", " ")
    cleaned = F.regexp_replace(cleaned, r"@[A-Za-z0-9_]+", " ")
    # Garder le mot du hashtag sans le symbole `#`
    cleaned = F.regexp_replace(cleaned, r"#", " ")
    # Retirer ponctuation/chiffres isolés tout en conservant les accents latins
    cleaned = F.regexp_replace(cleaned, r"[^a-zàâäéèêëîïôöùûüç\s'-]", " ")
    cleaned = F.regexp_replace(cleaned, r"[\r\n\t]+", " ")
    cleaned = F.regexp_replace(cleaned, r"\s{2,}", " ")
    cleaned = F.trim(cleaned)

    hashtags_col = F.expr(
        f"transform(regexp_extract_all(lower(coalesce({input_col}, '')), '#([A-Za-zÀ-ÖØ-öø-ÿ0-9_]{{2,}})', 1), x -> x)"
    )

    raw_str = F.coalesce(F.col(input_col).cast("string"), F.lit(""))
    char_len = F.length(raw_str).cast("double")
    # Signaux expressifs extraits AVANT suppression de la ponctuation
    exclamation_count = F.size(F.split(raw_str, "!")).cast("double") - F.lit(1.0)
    question_count = F.size(F.split(raw_str, r"\?")).cast("double") - F.lit(1.0)
    upper_count = F.length(F.regexp_replace(raw_str, r"[^A-ZÀ-ÖØ-Þ]", "")).cast("double")
    upper_ratio = F.when(char_len > 0, upper_count / char_len).otherwise(F.lit(0.0))
    # Log-échelle bornée pour éviter que la longueur domine le vecteur TF-IDF normalisé L2
    log_char_len = F.log1p(char_len) / F.lit(10.0)
    excl_capped = F.least(exclamation_count, F.lit(5.0)) / F.lit(5.0)
    quest_capped = F.least(question_count, F.lit(5.0)) / F.lit(5.0)

    return (
        df.withColumn("hashtags", hashtags_col)
        .withColumn("feat_excl", excl_capped)
        .withColumn("feat_quest", quest_capped)
        .withColumn("feat_upper_ratio", F.least(upper_ratio, F.lit(1.0)))
        .withColumn("feat_log_len", log_char_len)
        .withColumn(output_col, cleaned)
    )


def build_feature_stages(
    input_col: str = "nlp_text",
    output_col: str = "features",
    vocab_size: int = 25000,
    min_df: float = 2.0,
    use_bigrams: bool = True,
    l2_normalize: bool = True,
    include_expressive_features: bool = True,
) -> list:
    """Construit les stages Spark MLlib : Tokenization -> StopWords -> (Bigrams) -> TF-IDF -> L2 -> Signaux expressifs."""
    from pyspark.ml.feature import (
        CountVectorizer,
        IDF,
        NGram,
        Normalizer,
        RegexTokenizer,
        SQLTransformer,
        StopWordsRemover,
        VectorAssembler,
    )

    tokenizer = RegexTokenizer(
        inputCol=input_col,
        outputCol="raw_tokens",
        pattern=r"[\s'-]+",
        minTokenLength=2,
        toLowercase=True,
    )

    remover = StopWordsRemover(
        inputCol="raw_tokens",
        outputCol="clean_tokens",
        stopWords=MULTILINGUAL_STOPWORDS,
        caseSensitive=False,
    )

    stages: list = [tokenizer, remover]

    if use_bigrams:
        ngram = NGram(n=2, inputCol="clean_tokens", outputCol="bigrams")
        # Fusionne unigrammes + bigrammes pour capter les négations ("pas bon", "not great")
        merger = SQLTransformer(
            statement="SELECT *, concat(clean_tokens, bigrams) AS all_terms FROM __THIS__"
        )
        stages.extend([ngram, merger])
        tf_input_col = "all_terms"
    else:
        tf_input_col = "clean_tokens"

    count_vectorizer = CountVectorizer(
        inputCol=tf_input_col,
        outputCol="tf_features",
        vocabSize=vocab_size,
        minDF=min_df,
    )

    idf = IDF(
        inputCol="tf_features",
        outputCol="tfidf_raw" if l2_normalize else "tfidf_norm",
        minDocFreq=1,
    )
    stages.extend([count_vectorizer, idf])

    if l2_normalize:
        normalizer = Normalizer(inputCol="tfidf_raw", outputCol="tfidf_norm", p=2.0)
        stages.append(normalizer)

    if include_expressive_features:
        assembler = VectorAssembler(
            inputCols=["tfidf_norm", "feat_excl", "feat_quest", "feat_upper_ratio", "feat_log_len"],
            outputCol=output_col,
            handleInvalid="keep",
        )
        stages.append(assembler)
    else:
        # Alias propre si on désactive les features expressives
        stages.append(
            VectorAssembler(
                inputCols=["tfidf_norm"],
                outputCol=output_col,
                handleInvalid="keep",
            )
        )

    return stages

