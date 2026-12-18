"""Configuration Kafka centralisée et réutilisable pour tout le pipeline.

Toutes les valeurs sensibles ou liées à l'environnement sont lues depuis `.env`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class TopicSpec:
    """Spécification d'un topic Kafka."""

    name: str
    num_partitions: int
    replication_factor: int
    config: dict[str, str]


@dataclass(frozen=True)
class KafkaSettings:
    """Paramètres Kafka chargés depuis les variables d'environnement."""

    bootstrap_servers: str
    topic_posts: str
    topic_dlq: str
    num_partitions: int
    replication_factor: int

    @classmethod
    def from_env(cls) -> "KafkaSettings":
        return cls(
            bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
            topic_posts=os.getenv("KAFKA_TOPIC_POSTS", "social_posts"),
            topic_dlq=os.getenv("KAFKA_TOPIC_DLQ", "social_posts_dlq"),
            num_partitions=int(os.getenv("KAFKA_TOPIC_PARTITIONS", "3")),
            replication_factor=int(os.getenv("KAFKA_TOPIC_REPLICATION_FACTOR", "1")),
        )

    def get_admin_config(self) -> dict[str, Any]:
        return {
            "bootstrap.servers": self.bootstrap_servers,
            "client.id": "de-kafka-admin",
        }

    def get_producer_config(self, client_id: str = "de-social-producer") -> dict[str, Any]:
        """Configuration fiable du Producer : idempotence, acks=all, retries et compression."""
        return {
            "bootstrap.servers": self.bootstrap_servers,
            "client.id": client_id,
            "acks": "all",
            "enable.idempotence": True,
            "retries": 5,
            "retry.backoff.ms": 500,
            "delivery.timeout.ms": 30000,
            "request.timeout.ms": 10000,
            "linger.ms": 10,
            "compression.type": "snappy",
        }

    def get_consumer_config(
        self,
        group_id: str = "de-verification-consumer",
        auto_offset_reset: str = "earliest",
    ) -> dict[str, Any]:
        """Configuration standard d'un Consumer de test / vérification."""
        return {
            "bootstrap.servers": self.bootstrap_servers,
            "group.id": group_id,
            "auto.offset.reset": auto_offset_reset,
            "enable.auto.commit": True,
        }

    def get_topic_specs(self) -> list[TopicSpec]:
        """Retourne les spécifications des topics `social_posts` et `social_posts_dlq`."""
        return [
            TopicSpec(
                name=self.topic_posts,
                num_partitions=self.num_partitions,
                replication_factor=self.replication_factor,
                config={
                    "cleanup.policy": "delete",
                    "retention.ms": str(7 * 24 * 60 * 60 * 1000),  # 7 jours
                },
            ),
            TopicSpec(
                name=self.topic_dlq,
                num_partitions=1,
                replication_factor=self.replication_factor,
                config={
                    "cleanup.policy": "delete",
                    "retention.ms": str(14 * 24 * 60 * 60 * 1000),  # 14 jours pour audit DLQ
                },
            ),
        ]
