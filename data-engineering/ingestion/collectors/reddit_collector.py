"""Collecteur Reddit (API officielle OAuth2 gratuite + fallback JSON public).

Supporte deux modes :
1. **Mode OAuth2 officiel (recommandé)** : si `REDDIT_CLIENT_ID` et `REDDIT_CLIENT_SECRET`
   sont définis dans `.env`, le collecteur obtient un jeton gratuit `client_credentials`
   et interroge `https://oauth.reddit.com/r/<subreddit>/<listing>`.
2. **Mode JSON public** : sinon, interroge `https://www.reddit.com/r/<subreddit>/<listing>.json`
   avec un `User-Agent` dédié (peut être limité par Reddit selon l'IP).

Gère automatiquement :
- Les erreurs réseau / HTTP 403 / HTTP 429 (rate-limit) avec retries et backoff.
- La pseudonymisation des auteurs et le nettoyage PII via `SocialPost`.
- La déduplication par `post_id`.
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests
from dotenv import load_dotenv
from pydantic import ValidationError

from ingestion.collectors.dataset_collector import CollectionResult, CollectionStats
from ingestion.schemas.post_schema import SocialPost, utc_now_iso
from monitoring.logging_config import get_logger

load_dotenv()
logger = get_logger(__name__)


class RedditCollector:
    """Collecte les publications récentes depuis un ou plusieurs subreddits."""

    PUBLIC_URL = "https://www.reddit.com/r/{subreddit}/{listing}.json"
    OAUTH_URL = "https://oauth.reddit.com/r/{subreddit}/{listing}"
    TOKEN_URL = "https://www.reddit.com/api/v1/access_token"

    def __init__(
        self,
        subreddits: list[str] | None = None,
        user_agent: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        timeout_seconds: int = 15,
        max_retries: int = 3,
    ) -> None:
        env_subs = os.getenv("REDDIT_SUBREDDITS", "technology,python,datascience")
        self.subreddits = subreddits or [s.strip() for s in env_subs.split(",") if s.strip()]
        self.user_agent = user_agent or os.getenv("REDDIT_USER_AGENT", "BigDataSentimentProject/1.0")
        self.client_id = (
            client_id if client_id is not None else os.getenv("REDDIT_CLIENT_ID", "").strip()
        )
        self.client_secret = (
            client_secret
            if client_secret is not None
            else os.getenv("REDDIT_CLIENT_SECRET", "").strip()
        )
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.user_agent})
        self._access_token: str | None = None

    def _authenticate_oauth(self) -> str | None:
        """Récupère un token OAuth2 gratuit (grant_type=client_credentials) si configuré."""
        if not self.client_id or not self.client_secret:
            return None
        if self._access_token:
            return self._access_token

        try:
            response = self.session.post(
                self.TOKEN_URL,
                auth=(self.client_id, self.client_secret),
                data={"grant_type": "client_credentials"},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            token = response.json().get("access_token")
            if token:
                self._access_token = token
                logger.info("Authentification Reddit OAuth2 réussie")
                return token
        except (requests.RequestException, ValueError) as exc:
            logger.error(
                "Échec authentification Reddit OAuth2",
                extra={"error": str(exc)},
            )
        return None

    def _fetch_subreddit_json(
        self, subreddit: str, limit: int, listing: str = "new"
    ) -> list[dict[str, Any]]:
        """Interroge Reddit (OAuth2 si configuré, sinon endpoint JSON public) avec retries."""
        token = self._authenticate_oauth()
        if token:
            url = self.OAUTH_URL.format(subreddit=subreddit, listing=listing)
            headers = {"Authorization": f"Bearer {token}", "User-Agent": self.user_agent}
        else:
            url = self.PUBLIC_URL.format(subreddit=subreddit, listing=listing)
            headers = {"User-Agent": self.user_agent}

        params = {"limit": max(1, min(limit, 100))}

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.session.get(
                    url, params=params, headers=headers, timeout=self.timeout_seconds
                )
                if response.status_code == 429:
                    wait_seconds = 2 ** attempt
                    logger.warning(
                        "Rate-limit Reddit (429), nouvelle tentative",
                        extra={
                            "subreddit": subreddit,
                            "attempt": attempt,
                            "wait_seconds": wait_seconds,
                        },
                    )
                    time.sleep(wait_seconds)
                    continue

                if response.status_code == 403 and not token:
                    logger.warning(
                        "Reddit a refusé l'accès anonyme (HTTP 403). Renseignez REDDIT_CLIENT_ID "
                        "et REDDIT_CLIENT_SECRET dans .env (application gratuite Reddit).",
                        extra={"subreddit": subreddit},
                    )
                    return []

                response.raise_for_status()
                payload = response.json()
                children = payload.get("data", {}).get("children", [])
                return [child.get("data", {}) for child in children if isinstance(child, dict)]

            except (requests.RequestException, ValueError) as exc:
                logger.warning(
                    "Erreur lors de l'appel Reddit",
                    extra={"subreddit": subreddit, "attempt": attempt, "error": str(exc)},
                )
                if attempt < self.max_retries:
                    time.sleep(1.5 * attempt)

        logger.error("Échec définitif de collecte Reddit", extra={"subreddit": subreddit})
        return []

    def collect(self, limit_per_subreddit: int = 25, listing: str = "new") -> CollectionResult:
        """Collecte et normalise les posts de tous les subreddits configurés."""
        stats = CollectionStats(source_name="reddit")
        result = CollectionResult(stats=stats)
        seen_ids: set[str] = set()

        for subreddit in self.subreddits:
            raw_items = self._fetch_subreddit_json(
                subreddit, limit=limit_per_subreddit, listing=listing
            )
            collected_now = utc_now_iso()

            for item in raw_items:
                stats.total_received += 1
                item_id = item.get("id")
                title = (item.get("title") or "").strip()
                selftext = (item.get("selftext") or "").strip()
                combined_text = f"{title} — {selftext}" if selftext else title

                raw_score = item.get("ups", item.get("score", 0))
                likes_count = max(0, int(raw_score)) if isinstance(raw_score, (int, float)) else 0

                payload = {
                    "post_id": f"reddit_{item_id}" if item_id else None,
                    "source": "reddit",
                    "author_id": item.get("author"),
                    "text": combined_text,
                    "created_at": item.get("created_utc"),
                    "collected_at": collected_now,
                    "language": item.get("lang") or "en",
                    "likes_count": likes_count,
                    "comments_count": max(0, int(item.get("num_comments") or 0)),
                    "metadata": {
                        "subreddit": item.get("subreddit") or subreddit,
                        "permalink": item.get("permalink"),
                        "is_self": bool(item.get("is_self", False)),
                    },
                }

                try:
                    post = SocialPost(**payload)
                except ValidationError as exc:
                    stats.invalid_count += 1
                    result.invalid_records.append(
                        {
                            "raw_record": {"id": item_id, "subreddit": subreddit},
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
            "Collecte Reddit terminée",
            extra={
                "subreddits": self.subreddits,
                "total_received": stats.total_received,
                "valid_count": stats.valid_count,
                "invalid_count": stats.invalid_count,
                "duplicate_count": stats.duplicate_count,
            },
        )
        return result
