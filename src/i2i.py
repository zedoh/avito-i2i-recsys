"""Построение item-to-item схожести по ко-визитам в сессиях.

Идея: разбиваем историю каждого юзера на сессии (разрыв > SESSION_GAP).
Внутри сессии для каждой пары (a, b), где a раньше b по времени, добавляем
вес w(event_b) * exp(-(t_b - t_a) / PAIR_TAU). Это "пользователь посмотрел a,
потом перешёл к b" — направленный сигнал a -> b.

Схожесть нормализуем популярностью:
    sim(a, b) = co[a, b] / (pop_a^alpha * pop_b^(1 - alpha))

Результат сохраняем как top-K соседей на айтем в parquet.
"""
import numpy as np
import polars as pl
from src.config import (
    OUT_DIR, SESSION_GAP, MAX_SESSION_EVENTS, PAIR_TAU, MIN_PAIR_COUNT,
    TOP_N_NEIGHBORS, POP_ALPHA, EVENT_WEIGHT, DEDUPE_REPEATS,
    CONSECUTIVE_PAIRS,
)


def build_sessions(hist: pl.DataFrame, cutoff_us: int) -> pl.DataFrame:
    """Сессии по событиям с t < cutoff_us."""
    h = hist.filter(pl.col("event_time_offset_us") < cutoff_us)
    h = h.sort(["user_id", "event_time_offset_us"])
    if DEDUPE_REPEATS:
        # подряд идущие повторы одного айтема — шум, выкидываем
        h = h.filter((pl.col("item_id") != pl.col("item_id").shift(1).over("user_id")).fill_null(True))
    h = h.with_columns(
        (pl.col("event_time_offset_us").diff().over("user_id") > SESSION_GAP)
        .fill_null(True).alias("new_sess")
    )
    h = h.with_columns(pl.col("new_sess").cum_sum().over("user_id").alias("sess_id"))
    # ограничиваем сессию: оставляем последние MAX_SESSION_EVENTS событий
    h = h.with_columns(
        pl.col("event_time_offset_us").rank(method="ordinal", descending=True)
        .over(["user_id", "sess_id"]).alias("rev_rank")
    )
    h = h.filter(pl.col("rev_rank") <= MAX_SESSION_EVENTS)
    return h.select(["user_id", "sess_id", "item_id", "event_type_id",
                     "event_time_offset_us", "w"])


def build_pairs(sess: pl.DataFrame) -> pl.DataFrame:
    """Направленные пары a -> b внутри сессии с весами."""
    if CONSECUTIVE_PAIRS:
        # только последовательные события: марковский переход a -> следующий b
        s = sess.sort(["user_id", "sess_id", "event_time_offset_us"])
        s = s.with_columns([
            pl.col("item_id").shift(-1).over(["user_id", "sess_id"]).alias("item_b"),
            pl.col("event_time_offset_us").shift(-1).over(["user_id", "sess_id"]).alias("t_b"),
            pl.col("w").shift(-1).over(["user_id", "sess_id"]).alias("w_b"),
        ])
        s = s.filter(pl.col("item_b").is_not_null())
        s = s.filter(pl.col("item_id") != pl.col("item_b"))
        s = s.with_columns(
            (pl.col("w_b") * (-(pl.col("t_b") - pl.col("event_time_offset_us"))
                              / PAIR_TAU).exp()).alias("pair_w")
        )
        return s.select([pl.col("item_id").alias("item_a"), pl.col("item_b"),
                         pl.col("pair_w")])
    left = sess.rename({
        "item_id": "item_a", "event_time_offset_us": "t_a",
        "event_type_id": "et_a", "w": "w_a",
    })
    right = sess.rename({
        "item_id": "item_b", "event_time_offset_us": "t_b",
        "event_type_id": "et_b", "w": "w_b",
    })
    joined = left.join(right, on=["user_id", "sess_id"])
    joined = joined.filter(
        (pl.col("t_b") > pl.col("t_a")) & (pl.col("item_a") != pl.col("item_b"))
    )
    joined = joined.with_columns(
        (pl.col("w_b") * (-(pl.col("t_b") - pl.col("t_a")) / PAIR_TAU).exp())
        .alias("pair_w")
    )
    return joined.select(["item_a", "item_b", "pair_w"])


def aggregate_pairs(pairs: pl.DataFrame) -> pl.DataFrame:
    co = pairs.group_by(["item_a", "item_b"]).agg(pl.col("pair_w").sum().alias("co"))
    return co.filter(pl.col("co") >= 1.0)


def item_popularity(hist: pl.DataFrame, cutoff_us: int) -> pl.DataFrame:
    """Популярность айтема: сумма весов событий (до cutoff)."""
    h = hist.filter(pl.col("event_time_offset_us") < cutoff_us)
    pop = h.group_by("item_id").agg(
        pl.col("w").sum().alias("pop"),
        pl.col("event_type_id").eq(0).sum().alias("views"),
        pl.col("event_type_id").eq(1).sum().alias("favs"),
        pl.col("event_type_id").eq(2).sum().alias("msgs"),
    )
    return pop


def normalize_scores(co: pl.DataFrame, pop: pl.DataFrame) -> pl.DataFrame:
    """sim(a,b) = co / (pop_a^alpha * pop_b^(1-alpha)); топ-K соседей на айтем."""
    co = co.join(pop.select(["item_id", "pop"]).rename({"item_id": "item_a", "pop": "pop_a"}),
                 on="item_a")
    co = co.join(pop.select(["item_id", "pop"]).rename({"item_id": "item_b", "pop": "pop_b"}),
                 on="item_b")
    co = co.with_columns(
        (pl.col("co") / (pl.col("pop_a") ** POP_ALPHA * pl.col("pop_b") ** (1 - POP_ALPHA)))
        .alias("sim")
    )
    # детерминизм: округляем и добавляем tiebreaker по item_b,
    # иначе топ соседей может плавать между запусками
    co = co.with_columns(pl.col("co").round(6), pl.col("sim").round(9))
    co = co.filter(pl.col("co") >= MIN_PAIR_COUNT)
    co = co.sort(["item_a", "sim", "item_b"], descending=[False, True, False])
    top = co.group_by("item_a", maintain_order=True).head(TOP_N_NEIGHBORS)
    return top.select(["item_a", "item_b", "sim", "co"])


def build_i2i(hist: pl.DataFrame, cutoff_us: int, tag: str) -> pl.DataFrame:
    """Полный пайплайн i2i до cutoff_us, результат в OUT_DIR/i2i_{tag}.parquet."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sess = build_sessions(hist, cutoff_us)
    pairs = build_pairs(sess)
    del sess
    co = aggregate_pairs(pairs)
    del pairs
    pop = item_popularity(hist, cutoff_us)
    top = normalize_scores(co, pop)
    out = OUT_DIR / f"i2i_{tag}.parquet"
    top.write_parquet(out)
    pop.write_parquet(OUT_DIR / f"pop_{tag}.parquet")
    return top
