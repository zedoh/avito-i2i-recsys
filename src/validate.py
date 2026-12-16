"""Валидация на последних днях истории, без ликов.

Схема повторяет прод-сценарий: модель строится только по событиям до T_split,
для каждого валидационного запроса (view-событие (u, a, t), t >= T_split)
используется только история до t, а лейблы — последующие события юзера
в окне (t, t + LABEL_WINDOW].

Метрики:
  - hit@10: доля запросов, где хотя бы один лейбл попал в топ-10;
  - weighted recall@10: покрытие веса лейблов (view=1, favorite=5, msg=10);
  - coverage: доля запросов, где вернули ровно 10 айтемов.
"""
from __future__ import annotations

import numpy as np
import polars as pl
from src.config import (
    VAL_DAYS, VAL_BUFFER, VAL_MAX_REQUESTS, LABEL_WINDOW, SEED, DAY, US, TOP_K,
)


def make_validation_set(hist: pl.DataFrame, tmax: int) -> pl.DataFrame:
    """Сэмпл view-событий из последних VAL_DAYS дней как валидационные запросы."""
    t_start = tmax - VAL_DAYS * DAY
    views = hist.filter(
        (pl.col("event_type_id") == 0)
        & (pl.col("event_time_offset_us") >= t_start)
        & (pl.col("event_time_offset_us") <= tmax - VAL_BUFFER)
    ).select(["user_id", "item_id", "event_time_offset_us"])
    views = views.sample(n=min(VAL_MAX_REQUESTS, views.height), seed=SEED)
    views = views.with_row_index("i")
    return views.select(
        pl.format("val_{}", pl.col("i")).alias("request_id"),
        pl.col("user_id"),
        pl.col("item_id").alias("anchor_item_id"),
        pl.col("event_time_offset_us").alias("anchor_view_offset_us"),
    )


def _slice_for_val(hist: pl.DataFrame, val: pl.DataFrame, tmax: int) -> pl.DataFrame:
    """Узкий срез истории: только юзеры валидации и события после первого якоря.

    Без этого join раздувается до полной истории (сотни миллионов строк).
    """
    users = val["user_id"].unique()
    t_min = int(val["anchor_view_offset_us"].min())
    return hist.filter(
        pl.col("user_id").is_in(users)
        & (pl.col("event_time_offset_us") > t_min)
        & (pl.col("event_time_offset_us") <= tmax)
    )


def compute_labels(hist: pl.DataFrame, val: pl.DataFrame, tmax: int) -> dict:
    """Лейблы: события юзера в (t, min(t + LABEL_WINDOW, tmax)] кроме якоря."""
    h = _slice_for_val(hist, val, tmax)
    joined = val.join(h, on="user_id").filter(
        (pl.col("event_time_offset_us") > pl.col("anchor_view_offset_us"))
        & (pl.col("event_time_offset_us") <=
           pl.min_horizontal(pl.col("anchor_view_offset_us") + LABEL_WINDOW,
                             pl.lit(tmax)))
        & (pl.col("item_id") != pl.col("anchor_item_id"))
    )
    labels: dict = {}
    for rid, it, w in zip(joined["request_id"].to_list(),
                          joined["item_id"].to_list(),
                          joined["w"].to_list()):
        d = labels.get(rid)
        if d is None:
            d = {}
            labels[rid] = d
        d[it] = d.get(it, 0.0) + float(w)
    return labels


def compute_next_labels(hist: pl.DataFrame, val: pl.DataFrame, tmax: int) -> dict:
    """Первый последующий айтем юзера (любой тип события) — «next-item» лейбл."""
    h = _slice_for_val(hist, val, tmax)
    joined = val.join(h, on="user_id").filter(
        (pl.col("event_time_offset_us") > pl.col("anchor_view_offset_us"))
        & (pl.col("event_time_offset_us") <= tmax)
        & (pl.col("item_id") != pl.col("anchor_item_id"))
    )
    first = joined.group_by("request_id").agg(
        pl.col("item_id").sort_by("event_time_offset_us").first().alias("item"),
        pl.col("w").sort_by("event_time_offset_us").first().alias("w"),
    )
    return {r: (i, w) for r, i, w in zip(first["request_id"].to_list(),
                                         first["item"].to_list(),
                                         first["w"].to_list())}


def ndcg_at_k(preds: dict, labels: dict, k: int = 10) -> float:
    """NDCG@k по лейблам-весам: средняя по запросам с лейблами."""
    import math
    gains: list = []
    for rid, top in preds.items():
        lab = labels.get(rid, {})
        if not lab:
            continue
        dcg = sum(lab.get(b, 0.0) / math.log2(i + 2)
                  for i, b in enumerate(top[:k]))
        ideal = sorted(lab.values(), reverse=True)[:k]
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
        if idcg > 0:
            gains.append(dcg / idcg)
    return sum(gains) / len(gains) if gains else 0.0


def evaluate(preds: dict, labels: dict, next_labels: dict | None = None) -> dict:
    n_hit, n_req, w_num, w_den = 0, 0, 0.0, 0.0
    n_hit_views, n_req_views = 0, 0
    n_hit_strong, n_req_strong = 0, 0
    n_hit_next, n_req_next = 0, 0
    n_full = 0
    for rid, top in preds.items():
        lab = labels.get(rid, {})
        n_full += len(top) == TOP_K
        if lab:
            n_req += 1
            hit_w = sum(w for b, w in lab.items() if b in top)
            w_num += hit_w
            w_den += sum(lab.values())
            n_hit += hit_w > 0
            # отдельно: лейблы-просмотры и сильные лейблы (fav/msg)
            views = [b for b, w in lab.items() if w <= 1.0]
            strong = [b for b, w in lab.items() if w > 1.0]
            if views:
                n_req_views += 1
                n_hit_views += any(b in top for b in views)
            if strong:
                n_req_strong += 1
                n_hit_strong += any(b in top for b in strong)
        if next_labels is not None and rid in next_labels:
            n_req_next += 1
            n_hit_next += next_labels[rid][0] in top
    out = {
        "n_requests": len(preds),
        "requests_with_labels": n_req,
        "hit@10": n_hit / n_req if n_req else 0.0,
        "w_recall@10": w_num / w_den if w_den else 0.0,
        "hit@10_views": n_hit_views / n_req_views if n_req_views else 0.0,
        "hit@10_strong": n_hit_strong / n_req_strong if n_req_strong else 0.0,
        "coverage": n_full / len(preds) if preds else 0.0,
    }
    if next_labels is not None:
        out["next_hit@10"] = n_hit_next / n_req_next if n_req_next else 0.0
    out["ndcg@10"] = ndcg_at_k(preds, labels, 10)
    return out
