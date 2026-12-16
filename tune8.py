"""Гипотеза: платформа запрещает только контакты (favorite/message), а не просмотры.

    python tune8.py --tag train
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


def seen_contacts(hist: pl.DataFrame, requests: pl.DataFrame) -> pl.DataFrame:
    """(request_id, item_id) где до запроса были favorite/message (без view)."""
    reqs = requests.select(["request_id", "user_id", "anchor_view_offset_us"])
    users = set(requests["user_id"].unique().to_list())
    t_max = int(reqs["anchor_view_offset_us"].max())
    h = hist.filter(
        pl.col("user_id").is_in(users)
        & (pl.col("event_time_offset_us") < t_max)
        & (pl.col("event_type_id") != 0)  # только контакты: favorite/message
    ).select(["user_id", "item_id", "event_time_offset_us"])
    j = h.join(reqs, on="user_id")
    j = j.filter(pl.col("event_time_offset_us") < pl.col("anchor_view_offset_us"))
    return j.select(["request_id", "item_id"]).unique()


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
    seen_cont = seen_contacts(hist, val)
    uf = merge_user_features(
        build_user_features(hist, val),
        build_user_features(hist, val, window_us=7 * DAY, tau=2 * DAY,
                            event_type_id=1, max_items=10))
    print(f"setup {time.time() - t0:.0f}s", flush=True)

    from main import build_seen_by_request
    seen_everything = build_seen_by_request(hist, val)

    D = dict(use_incoming=False, cat_boost=1.5, w_user=0.5,
             cat_boost_user=0.8, region_boost=0.5, w_cat=0.15)
    configs = [
        ("exclude all seen (current)", dict(D, seen_pairs=seen_everything,
                                            exclude_seen=True)),
        ("exclude contacts only", dict(D, seen_pairs=seen_cont,
                                       exclude_seen=True)),
        ("contacts only, wu=1.0", dict(D, seen_pairs=seen_cont,
                                       exclude_seen=True, w_user=1.0)),
        ("contacts only, wc=0.3", dict(D, seen_pairs=seen_cont,
                                       exclude_seen=True, w_cat=0.3)),
        ("contacts only, cbu=1.0", dict(D, seen_pairs=seen_cont,
                                        exclude_seen=True,
                                        cat_boost_user=1.0)),
        ("contacts only, reg=0.8", dict(D, seen_pairs=seen_cont,
                                        exclude_seen=True,
                                        region_boost=0.8)),
        ("no exclusion at all", dict(D, seen_pairs=None, exclude_seen=False)),
        ("contacts only, wu=0.5 wc=0.05", dict(D, seen_pairs=seen_cont,
                                               exclude_seen=True, w_cat=0.05)),
    ]

    for name, kw in configs:
        t1 = time.time()
        preds = rank_requests_v2(model, val, uf, args.tag, **kw)
        m = evaluate(preds, labels, next_labels)
        ndcg_n = ndcg_at_k(preds, next_dict, 10)
        print(f"{name}: ndcg={m['ndcg@10']:.5f} ndcg_next={ndcg_n:.5f} "
              f"hit={m['hit@10']:.4f} next={m['next_hit@10']:.4f} "
              f"({time.time() - t1:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
