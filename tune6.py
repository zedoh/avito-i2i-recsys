"""Тюнинг под next-item: нормализация P(b|a) + окна истории юзера.

    python tune6.py --tag train
"""
import argparse
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import polars as pl

from src import data as d
from src.config import OUT_DIR, DAY, HOUR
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

    # sim = co / pop_a  (P(b|a)) на лету
    pop = pl.read_parquet(OUT_DIR / f"pop_{args.tag}.parquet")
    pop_a = pop.select([pl.col("item_id").alias("item_a"),
                        pl.col("pop").alias("pop_a")])
    model.i2i = (model.i2i.join(pop_a, on="item_a")
                 .with_columns((pl.col("co") / pl.col("pop_a")).alias("sim"))
                 .with_columns(pl.col("sim").round(9))
                 .sort("item_a", maintain_order=True))

    uf24 = merge_user_features(
        build_user_features(hist, val),
        build_user_features(hist, val, window_us=7 * DAY, tau=2 * DAY,
                            event_type_id=1, max_items=10))
    uf6 = merge_user_features(
        build_user_features(hist, val, window_us=6 * HOUR, tau=3 * HOUR),
        build_user_features(hist, val, window_us=7 * DAY, tau=2 * DAY,
                            event_type_id=1, max_items=10))
    uf1 = merge_user_features(
        build_user_features(hist, val, window_us=1 * HOUR, tau=1 * HOUR),
        build_user_features(hist, val, window_us=7 * DAY, tau=2 * DAY,
                            event_type_id=1, max_items=10))
    print(f"setup {time.time() - t0:.0f}s", flush=True)

    D = dict(seen_pairs=seen_pairs, exclude_seen=True, use_incoming=False,
             cat_boost=1.5, w_user=1.0, cat_boost_user=0.8, region_boost=0.5,
             w_cat=0.15)
    configs = [
        ("uf24 base", uf24, dict(D)),
        ("uf24 wu=0.5", uf24, dict(D, w_user=0.5)),
        ("uf24 wc=0.5", uf24, dict(D, w_cat=0.5)),
        ("uf24 cbu=1.5", uf24, dict(D, cat_boost_user=1.5)),
        ("uf24 cbu=0", uf24, dict(D, cat_boost_user=0.0)),
        ("uf6 base", uf6, dict(D)),
        ("uf6 wu=0.5", uf6, dict(D, w_user=0.5)),
        ("uf6 wc=0.5", uf6, dict(D, w_cat=0.5)),
        ("uf6 cbu=1.5", uf6, dict(D, cat_boost_user=1.5)),
        ("uf1 base", uf1, dict(D)),
        ("uf1 wu=0.5", uf1, dict(D, w_user=0.5)),
        ("uf1 wc=0.5", uf1, dict(D, w_cat=0.5)),
        ("uf1 cbu=1.5", uf1, dict(D, cat_boost_user=1.5)),
        ("uf1 cb=2.0", uf1, dict(D, cat_boost=2.0)),
        ("uf1 cbu=0", uf1, dict(D, cat_boost_user=0.0)),
    ]

    for name, uf, kw in configs:
        t1 = time.time()
        preds = rank_requests_v2(model, val, uf, args.tag, **kw)
        m = evaluate(preds, labels, next_labels)
        ndcg_n = ndcg_at_k(preds, next_dict, 10)
        print(f"{name}: ndcg={m['ndcg@10']:.5f} ndcg_next={ndcg_n:.5f} "
              f"hit={m['hit@10']:.4f} next={m['next_hit@10']:.4f} "
              f"({time.time() - t1:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
