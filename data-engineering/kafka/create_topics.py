"""Création idempotente des topics Kafka (`social_posts` et `social_posts_dlq`).

Peut être exécuté autant de fois que nécessaire sans erreur si les topics existent déjà.
"""

from __future__ import annotations

from confluent_kafka import KafkaError, KafkaException
from confluent_kafka.admin import AdminClient, NewTopic

from kafka.kafka_config import KafkaSettings
from monitoring.logging_config import get_logger

logger = get_logger(__name__)


def ensure_topics_exist(settings: KafkaSettings | None = None, timeout: float = 15.0) -> dict[str, int]:
    """Crée les topics manquants et retourne `{topic_name: partition_count}`."""
    cfg = settings or KafkaSettings.from_env()
    admin = AdminClient(cfg.get_admin_config())

    metadata = admin.list_topics(timeout=timeout)
    existing_topics = set(metadata.topics.keys())
    specs = cfg.get_topic_specs()

    topics_to_create: list[NewTopic] = []
    for spec in specs:
        if spec.name in existing_topics:
            logger.info(
                "Topic déjà existant",
                extra={
                    "topic": spec.name,
                    "partitions": len(metadata.topics[spec.name].partitions),
                },
            )
            continue

        topics_to_create.append(
            NewTopic(
                topic=spec.name,
                num_partitions=spec.num_partitions,
                replication_factor=spec.replication_factor,
                config=spec.config,
            )
        )

    if topics_to_create:
        futures = admin.create_topics(topics_to_create, operation_timeout=timeout)
        for topic_name, future in futures.items():
            try:
                future.result()
                logger.info("Topic Kafka créé avec succès", extra={"topic": topic_name})
            except KafkaException as exc:
                err = exc.args[0] if exc.args else None
                if err is not None and err.code() == KafkaError.TOPIC_ALREADY_EXISTS:
                    logger.info("Topic déjà existant (concurrent)", extra={"topic": topic_name})
                else:
                    logger.error(
                        "Erreur lors de la création du topic Kafka",
                        extra={"topic": topic_name, "error": str(exc)},
                    )
                    raise

    # Vérification finale auprès du broker
    refreshed = admin.list_topics(timeout=timeout)
    summary: dict[str, int] = {}
    for spec in specs:
        topic_meta = refreshed.topics.get(spec.name)
        if topic_meta is None or topic_meta.error is not None:
            raise RuntimeError(f"Le topic {spec.name!r} n'est pas disponible après création.")
        summary[spec.name] = len(topic_meta.partitions)

    logger.info("Vérification des topics terminée", extra={"topics": summary})
    return summary


def main() -> None:
    ensure_topics_exist()


if __name__ == "__main__":
    main()
