"""Дотюнинг под exclude_seen=True: исключаем айтемы, с которыми юзер уже контактировал.

    python tune3.py --tag train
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
    print(f"seen pairs: {seen_pairs.height}", flush=True)
    uf = merge_user_features(
        build_user_features(hist, val),
        build_user_features(hist, val, window_us=7 * DAY, tau=2 * DAY,
                            event_type_id=1, max_items=10))
    print(f"setup {time.time() - t0:.0f}s", flush=True)

    D = dict(seen_pairs=seen_pairs, exclude_seen=True, use_incoming=True,
             cat_boost=1.5, w_user=1.0, cat_boost_user=0.8, region_boost=0.5)
    configs = [
        ("wc=0.03", dict(D, w_cat=0.03)),
        ("wc=0.1", dict(D, w_cat=0.1)),
        ("wc=0.15", dict(D, w_cat=0.15)),
        ("wc=0.3", dict(D, w_cat=0.3)),
        ("wc=0.03 cbu=0.5", dict(D, w_cat=0.03, cat_boost_user=0.5)),
        ("wc=0.03 cbu=1.0", dict(D, w_cat=0.03, cat_boost_user=1.0)),
        ("wc=0.03 reg=0.3", dict(D, w_cat=0.03, region_boost=0.3)),
        ("wc=0.03 winc=0.8", dict(D, w_cat=0.03, w_incoming=0.8)),
        ("wc=0.03 cb=2.0", dict(D, w_cat=0.03, cat_boost=2.0)),
        ("wc=0.15 cbu=0.5", dict(D, w_cat=0.15, cat_boost_user=0.5)),
        ("wc=0.15 reg=0.3", dict(D, w_cat=0.15, region_boost=0.3)),
        ("wc=0.1 wu=1.5", dict(D, w_cat=0.1, w_user=1.5)),
    ]

    for name, kw in configs:
        t1 = time.time()
        preds = rank_requests_v2(model, val, uf, args.tag, **kw)
        m = evaluate(preds, labels, next_labels)
        print(f"{name}: hit={m['hit@10']:.4f} wrecall={m['w_recall@10']:.4f} "
              f"next={m['next_hit@10']:.4f} strong={m['hit@10_strong']:.4f} "
              f"views={m['hit@10_views']:.4f} cov={m['coverage']:.4f} "
              f"({time.time() - t1:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
