"""Финальная доводка конфигурации: масштабированный буст и лимит кандидатов.

    python tune2.py --tag train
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
    uf = merge_user_features(
        build_user_features(hist, val),
        build_user_features(hist, val, window_us=7 * DAY, tau=2 * DAY,
                            event_type_id=1, max_items=10))
    print(f"setup {time.time() - t0:.0f}s", flush=True)

    D = dict(seen_pairs=None, use_incoming=True, cat_boost=1.5, w_user=1.0,
             w_cat=0.0, cat_boost_user=0.8, region_boost=0.5)
    configs = [
        ("best: cbu=0.8+reg=0.5", dict(D)),
        ("cbu=1.0+reg=0.5", dict(D, cat_boost_user=1.0)),
        ("cbu=0.8+reg=0.5+winc=0.8", dict(D, w_incoming=0.8)),
        ("cbu=0.8+reg=0.5+wc=0.03", dict(D, w_cat=0.03)),
        ("+ scaled boost", dict(D, cat_boost_user_scaled=True)),
        ("+ limit user cands", dict(D, limit_user_cands=True)),
        ("+ scaled + limit", dict(D, cat_boost_user_scaled=True,
                                  limit_user_cands=True)),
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
