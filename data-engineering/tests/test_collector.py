"""Tests unitaires Pytest pour le schéma `SocialPost` et les collecteurs (CSV, Reddit, YouTube)."""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from ingestion.collectors.dataset_collector import DatasetCollector
from ingestion.collectors.reddit_collector import RedditCollector
from ingestion.collectors.youtube_collector import YouTubeCollector
from ingestion.schemas.post_schema import (
    SocialPost,
    anonymize_author_id,
    normalize_timestamp,
)


class TestSocialPostSchema:
    def test_valid_canonical_post(self):
        post = SocialPost(
            post_id="12345",
            source="reddit",
            author_id="user_001",
            text="This product is amazing!",
            created_at="2026-12-18T10:00:00Z",
            collected_at="2026-12-18T10:05:00Z",
            language="en",
            likes_count=25,
            comments_count=4,
            metadata={"subreddit": "tech"},
        )
        assert post.post_id == "12345"
        assert post.source == "reddit"
        assert post.author_id == "user_001"
        assert post.likes_count == 25
        assert post.comments_count == 4
        assert post.metadata == {"subreddit": "tech"}

    def test_pii_anonymization_and_metadata_sanitization(self):
        post = SocialPost(
            post_id="p_pii",
            source="YouTube",
            author_id="alice.martin@example.com",
            text="Great review!",
            created_at=1766052000,
            language="FR-fr",
            metadata={
                "video_id": "vid123",
                "email": "alice@example.com",
                "ip_address": "10.0.0.1",
                "phone": "+33600000000",
            },
        )
        assert post.source == "youtube"
        assert post.author_id.startswith("user_")
        assert "alice" not in post.author_id
        assert post.author_id == anonymize_author_id("alice.martin@example.com")
        assert post.language == "fr"
        assert post.metadata == {"video_id": "vid123"}

    def test_missing_optional_fields_use_defaults(self):
        post = SocialPost(
            post_id="p_defaults",
            source="csv",
            text="Minimal valid record",
            created_at="2026-12-18 12:30:00",
        )
        assert post.author_id == "anonymous"
        assert post.language == "unknown"
        assert post.likes_count == 0
        assert post.comments_count == 0
        assert post.metadata == {}
        assert post.created_at == "2026-12-18T12:30:00Z"
        assert post.collected_at.endswith("Z")

    @pytest.mark.parametrize(
        "raw_date,expected",
        [
            ("2026-12-18T10:00:00Z", "2026-12-18T10:00:00Z"),
            ("2026-12-18T12:00:00+02:00", "2026-12-18T10:00:00Z"),
            ("2026-12-18 10:00:00", "2026-12-18T10:00:00Z"),
            (1766052000, "2025-12-18T10:00:00Z"),
        ],
    )
    def test_timestamp_normalization(self, raw_date, expected):
        assert normalize_timestamp(raw_date) == expected

    @pytest.mark.parametrize(
        "bad_payload",
        [
            {"post_id": "", "source": "reddit", "text": "ok", "created_at": "2026-12-18T10:00:00Z"},
            {"post_id": "1", "source": "tiktok", "text": "ok", "created_at": "2026-12-18T10:00:00Z"},
            {"post_id": "1", "source": "reddit", "text": "   ", "created_at": "2026-12-18T10:00:00Z"},
            {"post_id": "1", "source": "reddit", "text": "ok", "created_at": "not-a-date"},
            {
                "post_id": "1",
                "source": "reddit",
                "text": "ok",
                "created_at": "2026-12-18T10:00:00Z",
                "likes_count": -1,
            },
        ],
    )
    def test_invalid_posts_rejected(self, bad_payload):
        with pytest.raises(ValidationError):
            SocialPost(**bad_payload)


class TestDatasetCollector:
    def test_collects_valid_deduplicates_and_isolates_invalid(self, tmp_path: Path):
        csv_file = tmp_path / "posts.csv"
        rows = [
            {
                "post_id": "id_1",
                "source": "reddit",
                "author_id": "user_001",
                "text": "First post",
                "created_at": "2026-12-18T10:00:00Z",
                "likes_count": "10",
                "comments_count": "2",
            },
            # Doublon exact de id_1
            {
                "post_id": "id_1",
                "source": "reddit",
                "author_id": "user_001",
                "text": "First post duplicate",
                "created_at": "2026-12-18T10:00:00Z",
                "likes_count": "10",
                "comments_count": "2",
            },
            # Invalide : texte vide
            {
                "post_id": "id_2",
                "source": "reddit",
                "author_id": "user_002",
                "text": "   ",
                "created_at": "2026-12-18T10:00:00Z",
                "likes_count": "0",
                "comments_count": "0",
            },
            # Invalide : post_id manquant alors que la colonne existe
            {
                "post_id": "",
                "source": "reddit",
                "author_id": "user_003",
                "text": "Missing ID",
                "created_at": "2026-12-18T10:00:00Z",
                "likes_count": "1",
                "comments_count": "0",
            },
        ]
        with csv_file.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        res = DatasetCollector(csv_file).collect()
        assert res.stats.total_received == 4
        assert res.stats.valid_count == 1
        assert res.stats.duplicate_count == 1
        assert res.stats.invalid_count == 2

    def test_kaggle_aliases_without_id_column(self, tmp_path: Path):
        csv_file = tmp_path / "kaggle_like.csv"
        with csv_file.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["tweet", "date", "user", "lang", "score"])
            writer.writeheader()
            writer.writerow(
                {
                    "tweet": "Love Apache Spark!",
                    "date": "2026-12-18 09:00:00",
                    "user": "raw_john_doe",
                    "lang": "en",
                    "score": "15",
                }
            )

        res = DatasetCollector(csv_file).collect()
        assert res.stats.valid_count == 1
        post = res.valid_posts[0]
        assert post.post_id.startswith("csv_")
        assert post.author_id.startswith("user_")
        assert post.likes_count == 15

    def test_missing_csv_raises_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            DatasetCollector(tmp_path / "does_not_exist.csv").collect()


class TestExternalApiCollectors:
    def test_reddit_collector_normalizes_mocked_response(self):
        collector = RedditCollector(subreddits=["python"], client_id="", client_secret="")
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": {
                "children": [
                    {
                        "data": {
                            "id": "abc123",
                            "title": "PySpark 3.5 tips",
                            "selftext": "Delta Lake is awesome",
                            "author": "real_reddit_user",
                            "created_utc": 1766052000,
                            "ups": -3,  # Score négatif borné à 0
                            "num_comments": 7,
                            "subreddit": "python",
                            "permalink": "/r/python/comments/abc123",
                            "is_self": True,
                        }
                    }
                ]
            }
        }
        collector.session.get = MagicMock(return_value=mock_response)

        res = collector.collect(limit_per_subreddit=5)
        assert res.stats.valid_count == 1
        post = res.valid_posts[0]
        assert post.post_id == "reddit_abc123"
        assert post.likes_count == 0
        assert post.comments_count == 7
        assert "real_reddit_user" not in post.author_id

    def test_youtube_collector_normalizes_mocked_comments(self):
        collector = YouTubeCollector(api_key="fake_key_for_test")
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "items": [
                {
                    "id": "ytc_01",
                    "snippet": {
                        "totalReplyCount": 3,
                        "topLevelComment": {
                            "snippet": {
                                "authorChannelId": {"value": "UC_CHANNEL_123"},
                                "textDisplay": "Super tutoriel Kafka !",
                                "publishedAt": "2026-12-18T10:15:00Z",
                                "likeCount": 18,
                            }
                        },
                    },
                }
            ]
        }
        collector.session.get = MagicMock(return_value=mock_response)

        res = collector.collect(video_ids=["vid_xyz"])
        assert res.stats.valid_count == 1
        post = res.valid_posts[0]
        assert post.post_id == "yt_ytc_01"
        assert post.source == "youtube"
        assert post.likes_count == 18
        assert post.comments_count == 3
        assert post.metadata == {"video_id": "vid_xyz"}

    def test_youtube_collector_without_key_returns_empty(self):
        res = YouTubeCollector(api_key="").collect(video_ids=["vid_xyz"])
        assert res.stats.total_received == 0
        assert res.valid_posts == []
