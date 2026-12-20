"""Générateur de jeux de données d'entraînement et de test hors ligne (FR / EN).

Permet de :
1. Tester rapidement tout le pipeline ML/NLP sans accès réseau (tests Pytest / smoke tests).
2. Générer un mini jeu de publications Silver simulées incluant un pic négatif réaliste
   pour valider la détection d'anomalies et l'analyse des tendances.
"""

from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Exemples variés FR / EN centrés sur les avis produits, services et marques
_SAMPLE_TEMPLATES: dict[str, dict[str, list[str]]] = {
    "fr": {
        "positive": [
            "Excellent produit, je recommande vivement à tout le monde ! #qualite",
            "Très satisfait de la batterie, elle tient deux jours complets #batterie",
            "Livraison rapide et emballage soigné, service client au top #livraison",
            "La nouvelle mise à jour est fluide et rapide, bravo à l'équipe #app",
            "Super rapport qualité prix, produit fiable et agréable à utiliser #prix",
            "Interface claire et intuitive, installation terminée en cinq minutes #ux",
            "Franchement impressionné par la qualité audio et le design moderne #audio",
            "Une expérience client parfaite, problème résolu en deux minutes #support",
            "J'adore cette marque, toujours innovante et proche des clients #marque",
            "Très bonne surprise à ce tarif, je rachèterai sans hésiter #achat",
        ],
        "negative": [
            "Très mauvaise expérience, le produit est tombé en panne après deux jours #panne",
            "Service client injoignable et livraison en retard de dix jours #livraison",
            "Beaucoup trop cher pour la qualité proposée, je vais le retourner #prix",
            "Déçu par la batterie qui tient à peine quelques heures #batterie",
            "L'application plante sans arrêt depuis la dernière mise à jour #bug",
            "Qualité décevante, finitions fragiles et écran mal calibré #qualite",
            "Impossible de contacter le support technique, vraiment frustrant #support",
            "Je ne recommande pas du tout ce service, perte de temps et d'argent #arnaque",
            "Produit reçu endommagé et aucun remboursement proposé #service",
            "Interface lente et confuse, bourrée de bugs bloquants #app",
        ],
        "neutral": [
            "Le produit est disponible en magasin depuis hier matin #disponibilite",
            "J'ai commandé la nouvelle version ce matin, livraison prévue lundi #commande",
            "La mise à jour 2.4 ajoute un nouveau menu de configuration #app",
            "Quelqu'un connaît les horaires d'ouverture du service client ? #support",
            "Le lancement officiel au Maroc aura lieu le mois prochain #lancement",
            "Voici les caractéristiques techniques annoncées pour ce modèle #spec",
            "Le prix affiché sur le site est identique à celui en boutique #prix",
            "Comparaison des deux modèles avant de prendre une décision #comparatif",
            "Article de presse résumant les annonces de la conférence #actu",
            "L'offre est valable dans les principales villes jusqu'à vendredi #promo",
        ],
    },
    "en": {
        "positive": [
            "Amazing product, battery lasts two full days and feels premium! #battery",
            "Super fast shipping and great customer support, highly recommend #shipping",
            "The latest update made the app much faster and cleaner #app",
            "Honestly impressed by the build quality at this price point #quality",
            "Best purchase this year, everything works smoothly out of the box #review",
            "Love the sound quality and comfortable design, worth every penny #audio",
            "Customer service resolved my issue in less than five minutes #support",
            "Reliable performance and intuitive interface, five stars #ux",
            "Exceeded all my expectations, definitely buying from this brand again #brand",
            "Clean packaging, easy setup, and fantastic overall value #value",
        ],
        "negative": [
            "Terrible experience, the device stopped working after three days #broken",
            "Customer support kept me waiting for an hour with no solution #support",
            "Way too expensive for what it offers, definitely returning it #price",
            "App keeps crashing constantly right after installing the update #bug",
            "Disappointed with the battery life, barely lasts half a day #battery",
            "Late delivery and damaged box, worst shopping experience ever #shipping",
            "Poor build quality and confusing documentation, waste of money #quality",
            "Very frustrating interface, slow loading and frequent errors #app",
            "Would not recommend this brand to anyone, awful reliability #brand",
            "Refund request ignored for two weeks, completely unacceptable #refund",
        ],
        "neutral": [
            "The new model is now available in stores starting today #launch",
            "I ordered the product yesterday and expect delivery on Friday #shipping",
            "Version 2.4 introduces a redesigned settings panel #update",
            "Does anyone know when the support center opens on weekends? #support",
            "Here is the official spec sheet published by the manufacturer #specs",
            "The price online matches the retail store listing #price",
            "Comparing the features of both models before deciding #review",
            "News summary covering the brand announcement this morning #news",
            "The promotion runs across major cities until the end of the week #promo",
            "Product launch event is scheduled for next Tuesday afternoon #launch",
        ],
    },
}

_MODIFIERS: dict[str, list[str]] = {
    "fr": ["", "Vraiment,", "Au quotidien,", "Globalement,", "Pour info,", "Honnêtement,"],
    "en": ["", "Honestly,", "Overall,", "FYI,", "So far,", "Just to share,"],
}


def generate_training_records(
    per_lang_per_class: int = 30,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Génère un jeu d'entraînement équilibré FR/EN à 3 classes (`negative`, `neutral`, `positive`)."""
    rng = random.Random(seed)
    records: list[dict[str, str]] = []
    idx = 0

    for lang in ("fr", "en"):
        for sentiment in ("negative", "neutral", "positive"):
            templates = _SAMPLE_TEMPLATES[lang][sentiment]
            modifiers = _MODIFIERS[lang]
            for i in range(per_lang_per_class):
                base = templates[i % len(templates)]
                prefix = modifiers[(i // len(templates)) % len(modifiers)]
                text = f"{prefix} {base}".strip() if prefix else base
                idx += 1
                records.append(
                    {
                        "id": f"sample_{lang}_{idx:05d}",
                        "text": text,
                        "sentiment": sentiment,
                        "language": lang,
                        "source": "sample_synthetic",
                        "split": "train" if rng.random() < 0.8 else "test",
                    }
                )

    rng.shuffle(records)
    return records


def write_sample_training_csv(
    output_path: str | Path,
    per_lang_per_class: int = 30,
    seed: int = 42,
) -> Path:
    """Écrit le jeu d'entraînement d'essai au format CSV standard."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = generate_training_records(per_lang_per_class=per_lang_per_class, seed=seed)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "text", "sentiment", "language", "source", "split"]
        )
        writer.writeheader()
        writer.writerows(records)

    return path


def generate_silver_like_posts(
    days: int = 10,
    posts_per_day: int = 15,
    spike_day_offset: int = 1,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Génère des posts mimant exactement le contrat Silver du Membre 1.

    Injecte volontairement un pic de commentaires négatifs sur le jour
    `days - spike_day_offset` pour démontrer la détection d'anomalies.
    """
    rng = random.Random(seed)
    now = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0)
    rows: list[dict[str, Any]] = []
    sources = ("reddit", "youtube", "simulator")
    counter = 0

    for day_idx in range(days):
        day_dt = now - timedelta(days=days - 1 - day_idx)
        is_spike = day_idx == (days - spike_day_offset)

        weights = [0.85, 0.08, 0.07] if is_spike else [0.20, 0.30, 0.50]
        count = posts_per_day * 2 if is_spike else posts_per_day

        for _ in range(count):
            counter += 1
            lang = rng.choices(["fr", "en"], weights=[0.45, 0.55], k=1)[0]
            sentiment = rng.choices(["negative", "neutral", "positive"], weights=weights, k=1)[0]
            if is_spike and sentiment == "negative":
                text = rng.choice(
                    [
                        "L'application plante sans arrêt depuis la dernière mise à jour #bug #panne"
                        if lang == "fr"
                        else "App keeps crashing constantly right after installing the update #bug #outage",
                        "Très mauvaise expérience, service client injoignable #bug #support"
                        if lang == "fr"
                        else "Customer support unavailable and major outage since morning #outage #support",
                    ]
                )
            else:
                text = rng.choice(_SAMPLE_TEMPLATES[lang][sentiment])

            created_dt = day_dt + timedelta(minutes=rng.randint(-300, 300))
            source = rng.choice(sources)
            rows.append(
                {
                    "post_id": f"{source}_{counter:06d}",
                    "source": source,
                    "author_id": f"user_{rng.randint(1, 200):03d}",
                    "text": text,
                    "text_raw": text,
                    "text_length": len(text),
                    "created_at": created_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "collected_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "created_date": created_dt.strftime("%Y-%m-%d"),
                    "language": lang,
                    "likes_count": rng.randint(0, 300),
                    "comments_count": rng.randint(0, 80),
                    "metadata": '{"topic": "product", "simulated": true}',
                    "ingestion_mode": "simulator",
                    "ingested_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "silver_processed_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )

    return rows

