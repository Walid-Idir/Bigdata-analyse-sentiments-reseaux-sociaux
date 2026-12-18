"""Producer Apache Kafka pour l'ingestion des publications sociales.

Fonctionnalités :
- Sérialisation JSON UTF-8.
- Clé Kafka = `post_id` (garantit le partitionnement déterministe par publication).
- Validation Pydantic avant envoi et routage automatique des messages invalides vers `social_posts_dlq`.
- Gestion des erreurs réseau / `BufferError` avec retries et backoff.
- Métriques structurées (`ProducerMetrics`) et support du gestionnaire de contexte (`with`).
- Interface CLI pour ingérer depuis : `simulator`, `csv`, `reddit`, `youtube`.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from typing import Any, Iterable

from confluent_kafka import KafkaException, Producer
from pydantic import ValidationError

from ingestion.collectors.dataset_collector import CollectionResult, DatasetCollector
from ingestion.collectors.reddit_collector import RedditCollector
from ingestion.collectors.youtube_collector import YouTubeCollector
from ingestion.schemas.post_schema import SocialPost, utc_now_iso
from kafka.kafka_config import KafkaSettings
from monitoring.logging_config import get_logger
from scripts.generate_data import stream_simulated_posts

logger = get_logger(__name__)


@dataclass
class ProducerMetrics:
    """Suivi des compteurs de publication Kafka."""

    attempted: int = 0
    delivered_posts: int = 0
    delivered_dlq: int = 0
    validation_errors: int = 0
    delivery_errors: int = 0


class SocialPostProducer:
    """Producer Kafka fiable avec gestion DLQ, retries et logs structurés."""

    def __init__(
        self,
        settings: KafkaSettings | None = None,
        producer_client: Any | None = None,
        max_retries: int = 3,
        retry_backoff_seconds: float = 0.5,
    ) -> None:
        self.settings = settings or KafkaSettings.from_env()
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self._producer = producer_client or Producer(self.settings.get_producer_config())
        self.metrics = ProducerMetrics()

    def __enter__(self) -> "SocialPostProducer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.flush()

    def _on_delivery(self, err: Any, msg: Any) -> None:
        """Callback déclenché par librdkafka à la confirmation ou à l'échec d'un message."""
        if err is not None:
            self.metrics.delivery_errors += 1
            logger.error(
                "Échec de livraison Kafka",
                extra={
                    "error": str(err),
                    "topic": msg.topic() if msg else None,
                },
            )
            return

        topic = msg.topic()
        if topic == self.settings.topic_dlq:
            self.metrics.delivered_dlq += 1
        else:
            self.metrics.delivered_posts += 1

        logger.debug(
            "Message livré à Kafka",
            extra={
                "topic": topic,
                "partition": msg.partition(),
                "offset": msg.offset(),
                "key": msg.key().decode("utf-8", errors="replace") if msg.key() else None,
            },
        )

    def _produce_with_retry(self, topic: str, key: str, payload_json: str) -> bool:
        """Envoie un message vers Kafka avec tentatives de réémission en cas d'erreur transitoire."""
        encoded_key = key.encode("utf-8")
        encoded_value = payload_json.encode("utf-8")

        for attempt in range(1, self.max_retries + 1):
            try:
                self._producer.produce(
                    topic=topic,
                    key=encoded_key,
                    value=encoded_value,
                    on_delivery=self._on_delivery,
                )
                self._producer.poll(0)
                return True
            except BufferError:
                logger.warning(
                    "Tampon Producer saturé (BufferError), vidage et nouvelle tentative",
                    extra={"topic": topic, "key": key, "attempt": attempt},
                )
                self._producer.poll(self.retry_backoff_seconds * attempt)
            except KafkaException as exc:
                logger.warning(
                    "Erreur Kafka lors de l'envoi, nouvelle tentative",
                    extra={"topic": topic, "key": key, "attempt": attempt, "error": str(exc)},
                )
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_seconds * attempt)

        self.metrics.delivery_errors += 1
        logger.error(
            "Abandon définitif de l'envoi après épuisement des tentatives",
            extra={"topic": topic, "key": key, "max_retries": self.max_retries},
        )
        return False

    def publish_dlq(
        self,
        raw_payload: Any,
        error_reason: Any,
        source_stage: str = "kafka_producer",
        key: str | None = None,
    ) -> bool:
        """Route un message invalide ou en erreur vers le topic `social_posts_dlq`."""
        dlq_key = key
        if not dlq_key and isinstance(raw_payload, dict):
            candidate = raw_payload.get("post_id")
            if candidate and str(candidate).strip():
                dlq_key = str(candidate).strip()
        dlq_key = dlq_key or "invalid_post"

        envelope = {
            "source_stage": source_stage,
            "failed_at": utc_now_iso(),
            "error_reason": error_reason,
            "original_payload": raw_payload,
        }
        payload_json = json.dumps(envelope, ensure_ascii=False, default=str)
        return self._produce_with_retry(
            topic=self.settings.topic_dlq,
            key=dlq_key,
            payload_json=payload_json,
        )

    def publish_post(self, record: SocialPost | dict[str, Any]) -> bool:
        """Valide une publication et la publie sur `social_posts` (ou sur la DLQ si invalide)."""
        self.metrics.attempted += 1

        if isinstance(record, SocialPost):
            post = record
        else:
            try:
                post = SocialPost(**record)
            except ValidationError as exc:
                self.metrics.validation_errors += 1
                logger.warning(
                    "Publication invalide routée vers DLQ",
                    extra={"errors": exc.errors(include_url=False)},
                )
                self.publish_dlq(
                    raw_payload=record,
                    error_reason=exc.errors(include_url=False),
                    source_stage="kafka_producer_validation",
                )
                return False

        return self._produce_with_retry(
            topic=self.settings.topic_posts,
            key=post.post_id,
            payload_json=post.to_json(),
        )

    def publish_batch(self, records: Iterable[SocialPost | dict[str, Any]]) -> ProducerMetrics:
        """Publie une séquence de publications puis force l'envoi (`flush`)."""
        for record in records:
            self.publish_post(record)
        self.flush()
        return self.metrics

    def publish_collection_result(self, result: CollectionResult) -> ProducerMetrics:
        """Publie les posts valides d'une collecte sur `social_posts` et les rejets sur la DLQ."""
        for post in result.valid_posts:
            self.publish_post(post)

        for invalid in result.invalid_records:
            self.metrics.attempted += 1
            self.metrics.validation_errors += 1
            self.publish_dlq(
                raw_payload=invalid.get("raw_record", invalid),
                error_reason=invalid.get("error", "collector_validation_error"),
                source_stage="collector_validation",
            )

        self.flush()
        return self.metrics

    def flush(self, timeout: float = 15.0) -> int:
        """Force la livraison de tous les messages en attente dans le tampon Kafka."""
        remaining = self._producer.flush(timeout=timeout)
        if remaining > 0:
            logger.warning(
                "Messages encore non livrés après flush",
                extra={"remaining_messages": remaining},
            )
        logger.info(
            "Bilan du Producer Kafka",
            extra={
                "attempted": self.metrics.attempted,
                "delivered_posts": self.metrics.delivered_posts,
                "delivered_dlq": self.metrics.delivered_dlq,
                "validation_errors": self.metrics.validation_errors,
                "delivery_errors": self.metrics.delivery_errors,
            },
        )
        return remaining


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publie des publications sociales vers Kafka (`social_posts` + `social_posts_dlq`)."
    )
    parser.add_argument(
        "--source",
        choices=["simulator", "csv", "reddit", "youtube"],
        default="simulator",
        help="Source des données à publier",
    )
    parser.add_argument("--count", type=int, default=20, help="Nombre de messages (simulator)")
    parser.add_argument("--delay", type=float, default=0.05, help="Délai entre messages en secondes (simulator)")
    parser.add_argument(
        "--invalid-ratio",
        type=float,
        default=0.1,
        help="Part d'anomalies simulées pour tester la DLQ (simulator)",
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default="data/raw/sample_social_posts.csv",
        help="Chemin du fichier CSV (source=csv)",
    )
    parser.add_argument(
        "--subreddits",
        type=str,
        default="",
        help="Liste de subreddits séparés par des virgules (source=reddit)",
    )
    parser.add_argument(
        "--video-ids",
        type=str,
        default="",
        help="Liste d'IDs vidéos YouTube séparés par des virgules (source=youtube)",
    )
    args = parser.parse_args()

    with SocialPostProducer() as producer:
        if args.source == "simulator":
            stream = stream_simulated_posts(
                count=args.count,
                delay_seconds=args.delay,
                invalid_ratio=args.invalid_ratio,
            )
            producer.publish_batch(stream)
        elif args.source == "csv":
            result = DatasetCollector(args.csv_path).collect()
            producer.publish_collection_result(result)
        elif args.source == "reddit":
            subs = [s.strip() for s in args.subreddits.split(",") if s.strip()] or None
            result = RedditCollector(subreddits=subs).collect(limit_per_subreddit=args.count)
            producer.publish_collection_result(result)
        elif args.source == "youtube":
            vids = [v.strip() for v in args.video_ids.split(",") if v.strip()]
            result = YouTubeCollector().collect(video_ids=vids, max_results_per_video=args.count)
            producer.publish_collection_result(result)


if __name__ == "__main__":
    main()
