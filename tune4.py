"""Тюнинг под NDCG@10 (позиция в выдаче важна).

    python tune4.py --tag train
"""
import argparse
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src import data as d
from src.config import DAY
from src.ranking import (
    Model, build_user_features, merge_user_features, rank_requests_v2,
)
from src.validate import (
    make_validation_set, compute_labels, compute_next_labels, evaluate,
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
    model = Model(args.tag)
    seen_pairs = build_seen_by_request(hist, val)
    uf = merge_user_features(
        build_user_features(hist, val),
        build_user_features(hist, val, window_us=7 * DAY, tau=2 * DAY,
                            event_type_id=1, max_items=10))
    print(f"setup {time.time() - t0:.0f}s", flush=True)

    D = dict(seen_pairs=seen_pairs, exclude_seen=True, use_incoming=True,
             cat_boost=1.5, w_user=1.0, cat_boost_user=0.8, region_boost=0.5,
             w_cat=0.15)
    configs = [
        ("current", dict(D)),
        ("wu=1.5", dict(D, w_user=1.5)),
        ("wu=2.0", dict(D, w_user=2.0)),
        ("wu=3.0", dict(D, w_user=3.0)),
        ("cb=1.0", dict(D, cat_boost=1.0)),
        ("cb=2.0", dict(D, cat_boost=2.0)),
        ("cbu=0.5", dict(D, cat_boost_user=0.5)),
        ("cbu=1.0", dict(D, cat_boost_user=1.0)),
        ("cbu=1.5", dict(D, cat_boost_user=1.5)),
        ("reg=0.8", dict(D, region_boost=0.8)),
        ("reg=1.0", dict(D, region_boost=1.0)),
        ("wc=0.05", dict(D, w_cat=0.05)),
        ("wc=0.3", dict(D, w_cat=0.3)),
        ("winc=0.8", dict(D, w_incoming=0.8)),
        ("winc=1.2", dict(D, w_incoming=1.2)),
        ("wu=2.0+cbu=1.0", dict(D, w_user=2.0, cat_boost_user=1.0)),
        ("wu=1.5+cb=2.0", dict(D, w_user=1.5, cat_boost=2.0)),
        ("wu=2.0+reg=0.8", dict(D, w_user=2.0, region_boost=0.8)),
    ]

    for name, kw in configs:
        t1 = time.time()
        preds = rank_requests_v2(model, val, uf, args.tag, **kw)
        m = evaluate(preds, labels, next_labels)
        print(f"{name}: ndcg={m['ndcg@10']:.5f} hit={m['hit@10']:.4f} "
              f"wrecall={m['w_recall@10']:.4f} next={m['next_hit@10']:.4f} "
              f"({time.time() - t1:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
