"""Нормализация sim в [0,1] по айтему: выравнивает масштаб якорного и юзер-сигнала.

    python tune7.py --tag train
"""
import argparse
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import polars as pl

from src import data as d
from src.config import DAY
from src.ranking import (
    Model, build_user_features, merge_user_features, rank_requests_v2,
)
from src.validate import (
    make_validation_set, compute_labels, compute_next_labels, evaluate,
    ndcg_at_k,
)
from main import build_seen_by_request


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    t0 = time.time()
    hist = d.load_history()
    tmax = int(hist["event_time_offset_us"].max())
    val = make_validation_set(hist, tmax)
    labels = compute_labels(hist, val, tmax)
    next_labels = compute_next_labels(hist, val, tmax)
    next_dict = {r: {i: w} for r, (i, w) in next_labels.items()}
    model = Model(args.tag)
    seen_pairs = build_seen_by_request(hist, val)
    uf = merge_user_features(
        build_user_features(hist, val),
        build_user_features(hist, val, window_us=7 * DAY, tau=2 * DAY,
                            event_type_id=1, max_items=10))
    print(f"setup {time.time() - t0:.0f}s", flush=True)

    i2i_raw = model.i2i
    i2i_norm = (i2i_raw
                .with_columns((pl.col("sim") / pl.col("sim").max().over("item_a"))
                              .round(9).alias("sim"))
                .sort("item_a", maintain_order=True))

    D = dict(seen_pairs=seen_pairs, exclude_seen=True, use_incoming=False,
             cat_boost=1.5, w_user=0.5, cat_boost_user=0.8, region_boost=0.5,
             w_cat=0.15)
    configs = [
        ("raw wu=0.5", i2i_raw, dict(D)),
        ("raw wu=1.0", i2i_raw, dict(D, w_user=1.0)),
        ("raw cbu=0", i2i_raw, dict(D, cat_boost_user=0.0)),
        ("norm wu=0.5", i2i_norm, dict(D)),
        ("norm wu=1.0", i2i_norm, dict(D, w_user=1.0)),
        ("norm wu=2.0", i2i_norm, dict(D, w_user=2.0)),
        ("norm wu=1.0 cbu=0", i2i_norm, dict(D, w_user=1.0, cat_boost_user=0.0)),
        ("norm wu=1.0 cb=2.0", i2i_norm, dict(D, w_user=1.0, cat_boost=2.0)),
        ("norm wu=1.0 wc=0.5", i2i_norm, dict(D, w_user=1.0, w_cat=0.5)),
        ("norm wu=1.0 cb=1.0", i2i_norm, dict(D, w_user=1.0, cat_boost=1.0)),
    ]

    for name, i2i_v, kw in configs:
        model.i2i = i2i_v
        t1 = time.time()
        preds = rank_requests_v2(model, val, uf, args.tag, **kw)
        m = evaluate(preds, labels, next_labels)
        ndcg_n = ndcg_at_k(preds, next_dict, 10)
        print(f"{name}: ndcg={m['ndcg@10']:.5f} ndcg_next={ndcg_n:.5f} "
              f"hit={m['hit@10']:.4f} next={m['next_hit@10']:.4f} "
              f"({time.time() - t1:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
