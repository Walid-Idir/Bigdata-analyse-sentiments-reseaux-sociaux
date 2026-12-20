"""Script de bootstrap idempotent pour Apache Superset (Membre 3).

Exécuté automatiquement par le service `superset-init` après `superset db upgrade`
et `superset init` (et ré-exécutable à chaud dans `bi-superset`) :
  1. Enregistre la connexion PostgreSQL `Sentiment Gold Warehouse`.
  2. Synchronise les 10 tables & vues Gold du schéma `analytics` comme Datasets Superset.
  3. Crée un Dashboard BI exécutif prêt à l'emploi :
     `Plateforme Big Data — Analyse des Sentiments (Gold BI)` avec 7 graphiques.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

ANALYTICS_TABLES: tuple[str, ...] = (
    "gold_sentiment_daily",
    "gold_sentiment_hourly",
    "gold_source_performance",
    "gold_trending_topics",
    "gold_anomaly_alerts",
    "gold_pipeline_health",
    "fact_social_posts_scored",
    "v_executive_kpis",
    "v_active_anomaly_alerts",
    "v_top_hashtags_sentiment",
)

DASHBOARD_SLUG = "sentiment-gold-bi-executive"
DASHBOARD_TITLE = "Plateforme Big Data — Analyse des Sentiments (Gold BI)"


def _adhoc_metric(column: str, aggregate: str = "SUM", label: str | None = None) -> dict[str, Any]:
    return {
        "expressionType": "SIMPLE",
        "column": {"column_name": column},
        "aggregate": aggregate,
        "label": label or f"{aggregate}({column})",
    }


def _build_query_context(ds_id: int, spec: dict[str, Any]) -> str:
    """Construit un `query_context` Superset 4.1 valide pour l'API et le rendu immédiat."""
    params = spec["params"]
    viz = spec["viz_type"]
    query: dict[str, Any] = {
        "filters": [],
        "extras": {"having": "", "where": ""},
        "applied_time_extras": {},
        "annotation_layers": [],
        "series_limit": 0,
        "order_desc": True,
        "url_params": {},
        "custom_params": {},
        "custom_form_data": {},
    }

    if viz == "big_number_total":
        query["columns"] = []
        query["metrics"] = [params["metric"]]
        query["row_limit"] = 1
    elif viz in {"echarts_timeseries_bar", "echarts_timeseries_line"}:
        query["columns"] = [params["x_axis"]]
        query["metrics"] = params["metrics"]
        query["orderby"] = [[params["x_axis"], True]]
        query["row_limit"] = 1000
    elif viz == "table" and params.get("query_mode") == "aggregate":
        query["columns"] = params["groupby"]
        query["metrics"] = params["metrics"]
        query["orderby"] = [[params["metrics"][0], False]]
        query["row_limit"] = params.get("row_limit", 50)
    else:
        query["columns"] = params.get("all_columns", [])
        query["metrics"] = []
        query["row_limit"] = params.get("row_limit", 100)

    qc = {
        "datasource": {"id": ds_id, "type": "table"},
        "force": False,
        "queries": [query],
        "form_data": params,
        "result_format": "json",
        "result_type": "full",
    }
    return json.dumps(qc, ensure_ascii=False)


def _chart_definitions(datasets: dict[str, Any]) -> list[dict[str, Any]]:
    """Construit les définitions des 7 graphiques Superset 4.1."""
    charts: list[dict[str, Any]] = []

    if "v_executive_kpis" in datasets:
        ds = datasets["v_executive_kpis"]
        charts.append(
            {
                "slice_name": "KPI — Total Posts Analysés",
                "viz_type": "big_number_total",
                "dataset": ds,
                "params": {
                    "datasource": f"{ds.id}__table",
                    "viz_type": "big_number_total",
                    "metric": _adhoc_metric("total_posts", "MAX", "Total Posts"),
                    "subheader": "Publications analysées (Gold)",
                    "y_axis_format": ",d",
                    "header_font_size": 0.4,
                    "subheader_font_size": 0.15,
                },
            }
        )
        charts.append(
            {
                "slice_name": "KPI — Net Sentiment Score",
                "viz_type": "big_number_total",
                "dataset": ds,
                "params": {
                    "datasource": f"{ds.id}__table",
                    "viz_type": "big_number_total",
                    "metric": _adhoc_metric("net_sentiment_score", "MAX", "Net Sentiment Score"),
                    "subheader": "Score global (-100 à +100)",
                    "y_axis_format": "+.2f",
                    "header_font_size": 0.4,
                    "subheader_font_size": 0.15,
                },
            }
        )
        charts.append(
            {
                "slice_name": "KPI — Confiance Moyenne ML",
                "viz_type": "big_number_total",
                "dataset": ds,
                "params": {
                    "datasource": f"{ds.id}__table",
                    "viz_type": "big_number_total",
                    "metric": _adhoc_metric("avg_model_confidence", "MAX", "Confiance ML"),
                    "subheader": "Score moyen de confiance NLP",
                    "y_axis_format": ".1%",
                    "header_font_size": 0.4,
                    "subheader_font_size": 0.15,
                },
            }
        )

    if "gold_source_performance" in datasets:
        ds = datasets["gold_source_performance"]
        charts.append(
            {
                "slice_name": "Sentiments par Plateforme (Reddit / YouTube / Simulator)",
                "viz_type": "echarts_timeseries_bar",
                "dataset": ds,
                "params": {
                    "datasource": f"{ds.id}__table",
                    "viz_type": "echarts_timeseries_bar",
                    "x_axis": "source",
                    "metrics": [
                        _adhoc_metric("positive_count", "SUM", "Positif"),
                        _adhoc_metric("neutral_count", "SUM", "Neutre"),
                        _adhoc_metric("negative_count", "SUM", "Négatif"),
                    ],
                    "groupby": [],
                    "stack": "Stack",
                    "show_legend": True,
                    "show_value": True,
                    "rich_tooltip": True,
                    "color_scheme": "supersetColors",
                },
            }
        )

    if "gold_sentiment_daily" in datasets:
        ds = datasets["gold_sentiment_daily"]
        charts.append(
            {
                "slice_name": "Évolution Journalière des Sentiments",
                "viz_type": "echarts_timeseries_line",
                "dataset": ds,
                "params": {
                    "datasource": f"{ds.id}__table",
                    "viz_type": "echarts_timeseries_line",
                    "x_axis": "created_date",
                    "metrics": [
                        _adhoc_metric("positive_count", "SUM", "Positif"),
                        _adhoc_metric("neutral_count", "SUM", "Neutre"),
                        _adhoc_metric("negative_count", "SUM", "Négatif"),
                    ],
                    "groupby": [],
                    "show_legend": True,
                    "markerEnabled": True,
                    "rich_tooltip": True,
                    "color_scheme": "supersetColors",
                },
            }
        )

    if "gold_trending_topics" in datasets:
        ds = datasets["gold_trending_topics"]
        charts.append(
            {
                "slice_name": "Top Tendances, Hashtags & Mots-clés",
                "viz_type": "table",
                "dataset": ds,
                "params": {
                    "datasource": f"{ds.id}__table",
                    "viz_type": "table",
                    "query_mode": "aggregate",
                    "groupby": ["term_type", "term", "dominant_sentiment"],
                    "metrics": [
                        _adhoc_metric("mention_count", "SUM", "Mentions"),
                        _adhoc_metric("avg_sentiment_score", "AVG", "Score Moyen"),
                    ],
                    "order_desc": True,
                    "row_limit": 25,
                    "include_search": True,
                    "show_cell_bars": True,
                    "color_pn": True,
                },
            }
        )

    if "gold_anomaly_alerts" in datasets:
        ds = datasets["gold_anomaly_alerts"]
        charts.append(
            {
                "slice_name": "Alertes & Pics d'Anomalies Négatives (Z-Score)",
                "viz_type": "table",
                "dataset": ds,
                "params": {
                    "datasource": f"{ds.id}__table",
                    "viz_type": "table",
                    "query_mode": "raw",
                    "all_columns": [
                        "window_key",
                        "severity",
                        "z_score",
                        "negative_ratio",
                        "total_posts",
                        "negative_count",
                        "top_negative_terms",
                        "recommended_action",
                    ],
                    "order_by_cols": ['["z_score", false]'],
                    "row_limit": 50,
                    "include_search": True,
                    "color_pn": True,
                },
            }
        )

    if "fact_social_posts_scored" in datasets:
        ds = datasets["fact_social_posts_scored"]
        charts.append(
            {
                "slice_name": "Dernières Publications Scorées (Détail ML)",
                "viz_type": "table",
                "dataset": ds,
                "params": {
                    "datasource": f"{ds.id}__table",
                    "viz_type": "table",
                    "query_mode": "raw",
                    "all_columns": [
                        "created_date",
                        "source",
                        "language",
                        "sentiment",
                        "confidence",
                        "likes_count",
                        "text",
                        "model_name",
                    ],
                    "order_by_cols": ['["created_date", false]'],
                    "row_limit": 100,
                    "include_search": True,
                    "page_length": 15,
                },
            }
        )

    return charts


def _build_dashboard_layout(slices: list[Any]) -> dict[str, Any]:
    """Assemble un layout Superset en grille 12 colonnes propre et lisible."""
    by_name = {s.slice_name: s for s in slices}

    def _chart_node(node_id: str, parent_id: str, slc: Any, width: int, height: int) -> dict[str, Any]:
        return {
            "type": "CHART",
            "id": node_id,
            "children": [],
            "parents": ["ROOT_ID", "GRID_ID", parent_id],
            "meta": {
                "width": width,
                "height": height,
                "chartId": slc.id,
                "sliceName": slc.slice_name,
            },
        }

    layout: dict[str, Any] = {
        "DASHBOARD_VERSION_KEY": "v2",
        "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
        "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": [], "parents": ["ROOT_ID"]},
        "HEADER_ID": {
            "id": "HEADER_ID",
            "type": "HEADER",
            "meta": {"text": DASHBOARD_TITLE},
        },
    }

    rows_spec: list[tuple[str, int, list[tuple[str, int]]]] = [
        (
            "ROW-KPI",
            28,
            [
                ("KPI — Total Posts Analysés", 4),
                ("KPI — Net Sentiment Score", 4),
                ("KPI — Confiance Moyenne ML", 4),
            ],
        ),
        (
            "ROW-CHARTS",
            52,
            [
                ("Sentiments par Plateforme (Reddit / YouTube / Simulator)", 6),
                ("Évolution Journalière des Sentiments", 6),
            ],
        ),
        (
            "ROW-TABLES",
            55,
            [
                ("Top Tendances, Hashtags & Mots-clés", 5),
                ("Alertes & Pics d'Anomalies Négatives (Z-Score)", 7),
            ],
        ),
        (
            "ROW-DETAIL",
            60,
            [
                ("Dernières Publications Scorées (Détail ML)", 12),
            ],
        ),
    ]

    chart_idx = 1
    for row_id, height, items in rows_spec:
        row_children: list[str] = []
        for title, width in items:
            slc = by_name.get(title)
            if slc is None:
                continue
            cid = f"CHART-{chart_idx}"
            chart_idx += 1
            layout[cid] = _chart_node(cid, row_id, slc, width=width, height=height)
            row_children.append(cid)
        if row_children:
            layout[row_id] = {
                "type": "ROW",
                "id": row_id,
                "children": row_children,
                "parents": ["ROOT_ID", "GRID_ID"],
                "meta": {"background": "BACKGROUND_TRANSPARENT"},
            }
            layout["GRID_ID"]["children"].append(row_id)

    return layout


def bootstrap() -> int:
    from superset.app import create_app

    app = create_app()
    with app.app_context():
        from superset import db
        from superset.connectors.sqla.models import SqlaTable
        from superset.models.core import Database
        from superset.models.dashboard import Dashboard
        from superset.models.slice import Slice

        pg_host = os.getenv("POSTGRES_HOST", "postgres-bi")
        pg_port = os.getenv("POSTGRES_PORT", "5432")
        pg_user = os.getenv("POSTGRES_USER", "sentiment_admin")
        pg_password = os.getenv("POSTGRES_PASSWORD", "sentiment_pass")
        pg_db = os.getenv("POSTGRES_ANALYTICS_DB", "sentiment_analytics")
        schema = os.getenv("ANALYTICS_SCHEMA", "analytics")

        uri = f"postgresql+psycopg2://{pg_user}:{pg_password}@{pg_host}:{pg_port}/{pg_db}"
        db_name = "Sentiment Gold Warehouse"

        database = db.session.query(Database).filter_by(database_name=db_name).first()
        if database is None:
            database = Database(
                database_name=db_name,
                sqlalchemy_uri=uri,
                expose_in_sqllab=True,
                allow_ctas=False,
                allow_cvas=False,
                allow_dml=False,
            )
            db.session.add(database)
            db.session.commit()
            print(f"[superset-bootstrap] Connexion créée : {db_name}")
        else:
            database.sqlalchemy_uri = uri
            db.session.commit()
            print(f"[superset-bootstrap] Connexion existante mise à jour : {db_name}")

        datasets: dict[str, SqlaTable] = {}
        registered = 0
        for table_name in ANALYTICS_TABLES:
            dataset = (
                db.session.query(SqlaTable)
                .filter_by(database_id=database.id, schema=schema, table_name=table_name)
                .first()
            )
            if dataset is None:
                dataset = SqlaTable(
                    table_name=table_name,
                    schema=schema,
                    database_id=database.id,
                )
                db.session.add(dataset)
                db.session.commit()
                registered += 1
            try:
                dataset.fetch_metadata()
                db.session.commit()
            except Exception as exc:
                print(f"[superset-bootstrap] Métadonnées différées pour {table_name}: {exc}")
            datasets[table_name] = dataset

        print(f"[superset-bootstrap] {registered} nouveaux datasets Gold enregistrés ({len(datasets)} total).")

        # Création / mise à jour idempotente des graphiques BI
        created_slices: list[Slice] = []
        for spec in _chart_definitions(datasets):
            ds = spec["dataset"]
            slc = db.session.query(Slice).filter_by(slice_name=spec["slice_name"]).first()
            params_str = json.dumps(spec["params"], ensure_ascii=False)
            qc_str = _build_query_context(ds.id, spec)
            if slc is None:
                slc = Slice(
                    slice_name=spec["slice_name"],
                    viz_type=spec["viz_type"],
                    datasource_id=ds.id,
                    datasource_type="table",
                    datasource_name=ds.table_name,
                    params=params_str,
                    query_context=qc_str,
                )
                db.session.add(slc)
            else:
                slc.viz_type = spec["viz_type"]
                slc.datasource_id = ds.id
                slc.datasource_type = "table"
                slc.datasource_name = ds.table_name
                slc.params = params_str
                slc.query_context = qc_str
            db.session.commit()
            created_slices.append(slc)

        # Création / mise à jour idempotente du Dashboard Exécutif Gold BI
        dashboard = db.session.query(Dashboard).filter_by(slug=DASHBOARD_SLUG).first()
        position_json = json.dumps(_build_dashboard_layout(created_slices), ensure_ascii=False)
        metadata_json = json.dumps(
            {
                "color_scheme": "supersetColors",
                "refresh_frequency": 30,
                "cross_filters_enabled": True,
                "show_native_filters": True,
            },
            ensure_ascii=False,
        )
        if dashboard is None:
            dashboard = Dashboard(
                dashboard_title=DASHBOARD_TITLE,
                slug=DASHBOARD_SLUG,
                position_json=position_json,
                json_metadata=metadata_json,
                published=True,
                slices=created_slices,
            )
            db.session.add(dashboard)
        else:
            dashboard.dashboard_title = DASHBOARD_TITLE
            dashboard.position_json = position_json
            dashboard.json_metadata = metadata_json
            dashboard.published = True
            dashboard.slices = created_slices
        db.session.commit()
        print(
            f"[superset-bootstrap] Dashboard '{DASHBOARD_TITLE}' prêt "
            f"(slug={DASHBOARD_SLUG}, {len(created_slices)} graphiques)."
        )
    return 0


if __name__ == "__main__":
    sys.exit(bootstrap())
