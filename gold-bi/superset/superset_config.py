"""Configuration Apache Superset — Plateforme Big Data d'Analyse des Sentiments (Membre 3)."""

from __future__ import annotations

import os

SECRET_KEY = os.getenv("SUPERSET_SECRET_KEY", "change-me-in-production-superset-secret-key")

POSTGRES_HOST = os.getenv("POSTGRES_HOST", "postgres-bi")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_USER = os.getenv("POSTGRES_USER", "sentiment_admin")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "sentiment_pass")

SQLALCHEMY_DATABASE_URI = os.getenv(
    "SUPERSET_METADATA_DB_URI",
    f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/superset",
)

# Sécurité & ergonomie développement/démonstration
WTF_CSRF_ENABLED = True
ENABLE_PROXY_FIX = True
ROW_LIMIT = 50000
SQLLAB_TIMEOUT = 120
SUPERSET_WEBSERVER_TIMEOUT = 120

FEATURE_FLAGS = {
    "DASHBOARD_NATIVE_FILTERS": True,
    "DASHBOARD_CROSS_FILTERS": True,
    "DASHBOARD_RBAC": True,
    "ENABLE_TEMPLATE_PROCESSING": True,
    "ALERT_REPORTS": False,
}

# Langues disponibles dans l'interface BI
BABEL_DEFAULT_LOCALE = "fr"
LANGUAGES = {
    "fr": {"flag": "fr", "name": "Français"},
    "en": {"flag": "us", "name": "English"},
}
