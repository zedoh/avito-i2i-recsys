"""Эксперименты с нормализацией схожести (без пересборки i2i).

sim_pf = co / (pop_a^alpha * pop_b^(1-alpha)):
  alpha=0.5 — текущая (симметричная)
  alpha=1.0 — P(b|a) = co/pop_a (вероятность перехода)
  alpha=0.7 — промежуточная

    python tune5.py --tag train
"""
import argparse
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import polars as pl

from src import data as d
from src.config import OUT_DIR, DAY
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
    pop = pl.read_parquet(OUT_DIR / f"pop_{args.tag}.parquet")
    pop_a = pop.select([pl.col("item_id").alias("item_a"),
                        pl.col("pop").alias("pop_a")])
    pop_b = pop.select([pl.col("item_id").alias("item_b"),
                        pl.col("pop").alias("pop_b")])
    i2i_orig = model.i2i
    print(f"setup {time.time() - t0:.0f}s", flush=True)

    D = dict(seen_pairs=seen_pairs, exclude_seen=True, use_incoming=True,
             cat_boost=1.5, w_user=1.0, cat_boost_user=0.8, region_boost=0.5,
             w_cat=0.15, w_incoming=1.2)

    for name, alpha in [("sim cos (0.5)", 0.5), ("sim P(b|a) (1.0)", 1.0),
                        ("sim blend (0.7)", 0.7), ("sim (0.3)", 0.3),
                        ("sim P(b|a) no-incoming", 1.0),
                        ("sim P(b|a) no-catboost", 1.0)]:
        kw = dict(D)
        if name.endswith("no-incoming"):
            kw["use_incoming"] = False
        if name.endswith("no-catboost"):
            kw["cat_boost"] = 0.0
            kw["cat_boost_user"] = 0.0
            kw["region_boost"] = 0.0
        if alpha != 0.5 or name.startswith("sim P"):
            i2i_v = (i2i_orig.join(pop_a, on="item_a").join(pop_b, on="item_b")
                     .with_columns((pl.col("co") / (pl.col("pop_a") ** alpha *
                                   pl.col("pop_b") ** (1.0 - alpha)))
                                   .alias("sim")))
            i2i_v = i2i_v.with_columns(pl.col("sim").round(9))
            model.i2i = i2i_v.sort("item_a", maintain_order=True)
        else:
            model.i2i = i2i_orig
        t1 = time.time()
        preds = rank_requests_v2(model, val, uf, args.tag, **kw)
        m = evaluate(preds, labels, next_labels)
        ndcg_n = ndcg_at_k(preds, next_dict, 10)
        print(f"{name}: ndcg={m['ndcg@10']:.5f} ndcg_next={ndcg_n:.5f} "
              f"hit={m['hit@10']:.4f} next={m['next_hit@10']:.4f} "
              f"({time.time() - t1:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
