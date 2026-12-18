"""Collecteur YouTube Data API v3 (quota gratuit 10 000 unités/jour).

Récupère les commentaires publics d'une ou plusieurs vidéos YouTube via l'endpoint
officiel `commentThreads` (coût : 1 unité par requête) et les uniformise vers `SocialPost`.

La clé `YOUTUBE_API_KEY` est lue exclusivement depuis `.env` (jamais en dur dans le code).
"""

from __future__ import annotations

import os
from typing import Any

import requests
from dotenv import load_dotenv
from pydantic import ValidationError

from ingestion.collectors.dataset_collector import CollectionResult, CollectionStats
from ingestion.schemas.post_schema import SocialPost, utc_now_iso
from monitoring.logging_config import get_logger

load_dotenv()
logger = get_logger(__name__)


class YouTubeCollector:
    """Collecte les commentaires publics YouTube via YouTube Data API v3."""

    COMMENTS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"

    def __init__(self, api_key: str | None = None, timeout_seconds: int = 15) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("YOUTUBE_API_KEY", "").strip()
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()

    def _fetch_video_comments(self, video_id: str, max_results: int = 50) -> list[dict[str, Any]]:
        """Appelle l'endpoint `commentThreads` pour une vidéo donnée."""
        if not self.api_key:
            logger.warning(
                "YOUTUBE_API_KEY absente dans .env : collecte YouTube ignorée.",
                extra={"video_id": video_id},
            )
            return []

        params = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": max(1, min(max_results, 100)),
            "textFormat": "plainText",
            "order": "time",
            "key": self.api_key,
        }

        try:
            response = self.session.get(
                self.COMMENTS_URL, params=params, timeout=self.timeout_seconds
            )
            if response.status_code == 403:
                logger.error(
                    "Quota YouTube dépassé ou clé API invalide (HTTP 403)",
                    extra={"video_id": video_id},
                )
                return []
            response.raise_for_status()
            payload = response.json()
            return payload.get("items", [])
        except (requests.RequestException, ValueError) as exc:
            logger.error(
                "Erreur lors de la collecte YouTube",
                extra={"video_id": video_id, "error": str(exc)},
            )
            return []

    def collect(self, video_ids: list[str], max_results_per_video: int = 50) -> CollectionResult:
        """Collecte et normalise les commentaires d'une liste de vidéos YouTube."""
        stats = CollectionStats(source_name="youtube")
        result = CollectionResult(stats=stats)
        seen_ids: set[str] = set()

        for video_id in video_ids:
            raw_items = self._fetch_video_comments(video_id, max_results=max_results_per_video)
            collected_now = utc_now_iso()

            for item in raw_items:
                stats.total_received += 1
                comment_id = item.get("id")
                top_snippet = item.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
                reply_count = item.get("snippet", {}).get("totalReplyCount", 0)

                # Utiliser l'ID de chaîne (ou le nom) qui sera pseudonymisé par SocialPost
                raw_author = (
                    top_snippet.get("authorChannelId", {}).get("value")
                    or top_snippet.get("authorDisplayName")
                )

                payload = {
                    "post_id": f"yt_{comment_id}" if comment_id else None,
                    "source": "youtube",
                    "author_id": raw_author,
                    "text": top_snippet.get("textDisplay"),
                    "created_at": top_snippet.get("publishedAt"),
                    "collected_at": collected_now,
                    "language": "unknown",
                    "likes_count": max(0, int(top_snippet.get("likeCount") or 0)),
                    "comments_count": max(0, int(reply_count or 0)),
                    "metadata": {
                        "video_id": video_id,
                    },
                }

                try:
                    post = SocialPost(**payload)
                except ValidationError as exc:
                    stats.invalid_count += 1
                    result.invalid_records.append(
                        {
                            "raw_record": {"id": comment_id, "video_id": video_id},
                            "error": exc.errors(include_url=False),
                            "failed_at": utc_now_iso(),
                        }
                    )
                    continue

                if post.post_id in seen_ids:
                    stats.duplicate_count += 1
                    continue

                seen_ids.add(post.post_id)
                result.valid_posts.append(post)
                stats.valid_count += 1

        logger.info(
            "Collecte YouTube terminée",
            extra={
                "video_count": len(video_ids),
                "total_received": stats.total_received,
                "valid_count": stats.valid_count,
                "invalid_count": stats.invalid_count,
                "duplicate_count": stats.duplicate_count,
            },
        )
        return result
