"""Раунд 5: подбор cat_boost_user.

python experiments.py --tag train
"""
import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src import data as d
from src.config import DAY
from src.ranking import (
    Model, build_user_features, merge_user_features, rank_requests_v2,
)
from src.validate import (
    make_validation_set, compute_labels, compute_next_labels, evaluate,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    hist = d.load_history()
    tmax = int(hist["event_time_offset_us"].max())
    val = make_validation_set(hist, tmax)
    labels = compute_labels(hist, val, tmax)
    next_labels = compute_next_labels(hist, val, tmax)
    print(f"val requests: {val.height}, with labels: {sum(1 for v in labels.values() if v)}")

    model = Model(args.tag)
    uf24 = build_user_features(hist, val)
    uf_fav7 = build_user_features(hist, val, window_us=7 * DAY, tau=2 * DAY,
                                  event_type_id=1, max_items=10)
    uf_merged = merge_user_features(uf24, uf_fav7)
    print("features ready\n", flush=True)

    configs = [
        ("cbu=0.5", uf_merged, dict(seen_pairs=None, use_incoming=True, cat_boost=1.5,
                                    w_user=1.0, w_cat=0.0, cat_boost_user=0.5)),
        ("cbu=0.8", uf_merged, dict(seen_pairs=None, use_incoming=True, cat_boost=1.5,
                                    w_user=1.0, w_cat=0.0, cat_boost_user=0.8)),
        ("cbu=1.0", uf_merged, dict(seen_pairs=None, use_incoming=True, cat_boost=1.5,
                                    w_user=1.0, w_cat=0.0, cat_boost_user=1.0)),
        ("cbu=1.5", uf_merged, dict(seen_pairs=None, use_incoming=True, cat_boost=1.5,
                                    w_user=1.0, w_cat=0.0, cat_boost_user=1.5)),
        ("cbu=2.0", uf_merged, dict(seen_pairs=None, use_incoming=True, cat_boost=1.5,
                                    w_user=1.0, w_cat=0.0, cat_boost_user=2.0)),
        ("cbu=1.0 scaled", uf_merged, dict(seen_pairs=None, use_incoming=True, cat_boost=1.5,
                                           w_user=1.0, w_cat=0.0, cat_boost_user=1.0,
                                           cat_boost_user_scaled=True)),
        ("cbu=0.5 cb=2.0", uf_merged, dict(seen_pairs=None, use_incoming=True, cat_boost=2.0,
                                           w_user=1.0, w_cat=0.0, cat_boost_user=0.5)),
        ("cbu=0.5 wu=1.2", uf_merged, dict(seen_pairs=None, use_incoming=True, cat_boost=1.5,
                                           w_user=1.2, w_cat=0.0, cat_boost_user=0.5)),
        ("cbu=0.5 wu=1.5", uf_merged, dict(seen_pairs=None, use_incoming=True, cat_boost=1.5,
                                           w_user=1.5, w_cat=0.0, cat_boost_user=0.5)),
        ("cbu=1.0 wu=1.2", uf_merged, dict(seen_pairs=None, use_incoming=True, cat_boost=1.5,
                                           w_user=1.2, w_cat=0.0, cat_boost_user=1.0)),
    ]
    for name, uf, kw in configs:
        preds = rank_requests_v2(model, val, uf, args.tag, **kw)
        m = evaluate(preds, labels, next_labels)
        print(f"{name}: hit={m['hit@10']:.4f} wrecall={m['w_recall@10']:.4f} "
              f"next={m['next_hit@10']:.4f} strong={m['hit@10_strong']:.4f} "
              f"views={m['hit@10_views']:.4f} cov={m['coverage']:.4f}", flush=True)


if __name__ == "__main__":
    main()
