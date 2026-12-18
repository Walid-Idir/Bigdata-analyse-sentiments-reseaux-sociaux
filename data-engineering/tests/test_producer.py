"""Tests unitaires Pytest pour le Kafka Producer (`ingestion/producer.py`)."""

from __future__ import annotations

import json
from typing import Any

from ingestion.collectors.dataset_collector import CollectionResult, CollectionStats
from ingestion.producer import SocialPostProducer
from ingestion.schemas.post_schema import SocialPost
from kafka.kafka_config import KafkaSettings


class _FakeKafkaMessage:
    def __init__(self, topic: str, key: bytes, value: bytes) -> None:
        self._topic = topic
        self._key = key
        self._value = value

    def topic(self) -> str:
        return self._topic

    def key(self) -> bytes:
        return self._key

    def partition(self) -> int:
        return 0

    def offset(self) -> int:
        return 1


class _FakeKafkaProducerClient:
    """Mock déterministe de `confluent_kafka.Producer` pour les tests unitaires."""

    def __init__(self, fail_buffer_times: int = 0, delivery_error: str | None = None) -> None:
        self.messages: list[tuple[str, str, dict[str, Any]]] = []
        self.fail_buffer_times = fail_buffer_times
        self.delivery_error = delivery_error
        self.flushed = False
        self.poll_calls = 0

    def produce(self, topic: str, key: bytes, value: bytes, on_delivery=None) -> None:
        if self.fail_buffer_times > 0:
            self.fail_buffer_times -= 1
            raise BufferError("Local producer queue is full")

        self.messages.append((topic, key.decode("utf-8"), json.loads(value.decode("utf-8"))))
        if on_delivery is not None:
            on_delivery(self.delivery_error, _FakeKafkaMessage(topic, key, value))

    def poll(self, timeout: float) -> int:
        self.poll_calls += 1
        return 0

    def flush(self, timeout: float = 15.0) -> int:
        self.flushed = True
        return 0


def _test_settings() -> KafkaSettings:
    return KafkaSettings(
        bootstrap_servers="localhost:9092",
        topic_posts="social_posts",
        topic_dlq="social_posts_dlq",
        num_partitions=3,
        replication_factor=1,
    )


def test_publish_valid_post_uses_post_id_as_key():
    fake = _FakeKafkaProducerClient()
    with SocialPostProducer(settings=_test_settings(), producer_client=fake) as producer:
        ok = producer.publish_post(
            {
                "post_id": "post_123",
                "source": "reddit",
                "text": "Kafka works great!",
                "created_at": "2026-12-18T10:00:00Z",
            }
        )

    assert ok is True
    assert fake.flushed is True
    assert len(fake.messages) == 1
    topic, key, payload = fake.messages[0]
    assert topic == "social_posts"
    assert key == "post_123"
    assert payload["post_id"] == "post_123"
    assert producer.metrics.delivered_posts == 1
    assert producer.metrics.delivered_dlq == 0


def test_publish_invalid_post_routes_to_dlq():
    fake = _FakeKafkaProducerClient()
    with SocialPostProducer(settings=_test_settings(), producer_client=fake) as producer:
        ok = producer.publish_post(
            {
                "post_id": "bad_001",
                "source": "reddit",
                "text": "   ",
                "created_at": "2026-12-18T10:00:00Z",
            }
        )

    assert ok is False
    assert len(fake.messages) == 1
    topic, key, envelope = fake.messages[0]
    assert topic == "social_posts_dlq"
    assert key == "bad_001"
    assert envelope["source_stage"] == "kafka_producer_validation"
    assert "error_reason" in envelope
    assert producer.metrics.validation_errors == 1
    assert producer.metrics.delivered_dlq == 1


def test_publish_retries_on_buffer_error():
    fake = _FakeKafkaProducerClient(fail_buffer_times=2)
    with SocialPostProducer(
        settings=_test_settings(),
        producer_client=fake,
        max_retries=3,
        retry_backoff_seconds=0.0,
    ) as producer:
        ok = producer.publish_post(
            SocialPost(
                post_id="retry_001",
                source="simulator",
                text="Retry succeeds on attempt 3",
                created_at="2026-12-18T10:00:00Z",
            )
        )

    assert ok is True
    assert fake.poll_calls >= 2
    assert producer.metrics.delivered_posts == 1
    assert producer.metrics.delivery_errors == 0


def test_delivery_callback_tracks_broker_error():
    fake = _FakeKafkaProducerClient(delivery_error="Broker transport failure")
    with SocialPostProducer(settings=_test_settings(), producer_client=fake) as producer:
        producer.publish_post(
            SocialPost(
                post_id="err_001",
                source="reddit",
                text="Will fail on broker callback",
                created_at="2026-12-18T10:00:00Z",
            )
        )

    assert producer.metrics.delivery_errors == 1
    assert producer.metrics.delivered_posts == 0


def test_publish_collection_result_splits_valid_and_invalid():
    fake = _FakeKafkaProducerClient()
    valid_post = SocialPost(
        post_id="col_1",
        source="csv",
        text="Clean CSV row",
        created_at="2026-12-18T10:00:00Z",
    )
    collection = CollectionResult(
        valid_posts=[valid_post],
        invalid_records=[{"raw_record": {"post_id": "col_bad"}, "error": "invalid_date"}],
        stats=CollectionStats(source_name="csv", total_received=2, valid_count=1, invalid_count=1),
    )

    with SocialPostProducer(settings=_test_settings(), producer_client=fake) as producer:
        metrics = producer.publish_collection_result(collection)

    assert metrics.delivered_posts == 1
    assert metrics.delivered_dlq == 1
    assert metrics.validation_errors == 1
    assert [m[0] for m in fake.messages] == ["social_posts", "social_posts_dlq"]
