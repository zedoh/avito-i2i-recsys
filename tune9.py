"""Тюнинг под платформенную метрику: лейблы только среди НОВЫХ айтемов юзера.

Платформа запрещает рекомендовать уже виденные айтемы, значит и лейблы
у неё — только новые для пользователя объявления. Наша обычная валидация
учитывала и повторные просмотры (которые недостижимы), поэтому веса
подбирались не под ту цель.

    python tune9.py --tag train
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
    model = Model(args.tag)
    seen_pairs = build_seen_by_request(hist, val)

    # платформенные лейблы: только айтемы, которых юзер ещё не видел
    seen_map: dict = {}
    for rid, it in zip(seen_pairs["request_id"].to_list(),
                       seen_pairs["item_id"].to_list()):
        seen_map.setdefault(rid, set()).add(it)
    new_labels: dict = {}
    for rid, lab in labels.items():
        s = seen_map.get(rid, set())
        nd = {i: w for i, w in lab.items() if i not in s}
        if nd:
            new_labels[rid] = nd
    print(f"labels: {len(labels)} -> new-only: {len(new_labels)}", flush=True)

    uf = merge_user_features(
        build_user_features(hist, val),
        build_user_features(hist, val, window_us=7 * DAY, tau=2 * DAY,
                            event_type_id=1, max_items=10))
    print(f"setup {time.time() - t0:.0f}s", flush=True)

    D = dict(seen_pairs=seen_pairs, exclude_seen=True, use_incoming=False,
             cat_boost=1.5, w_user=0.5, cat_boost_user=0.8, region_boost=0.5,
             w_cat=0.15)
    configs = [
        ("current", dict(D)),
        ("wu=1.0", dict(D, w_user=1.0)),
        ("wc=0.3", dict(D, w_cat=0.3)),
        ("wc=0.5", dict(D, w_cat=0.5)),
        ("cbu=0.5", dict(D, cat_boost_user=0.5)),
        ("cbu=1.0", dict(D, cat_boost_user=1.0)),
        ("cbu=1.2", dict(D, cat_boost_user=1.2)),
        ("reg=0.8", dict(D, region_boost=0.8)),
        ("cb=2.0", dict(D, cat_boost=2.0)),
        ("wc=0.3 cbu=1.0", dict(D, w_cat=0.3, cat_boost_user=1.0)),
        ("wc=0.3 reg=0.8", dict(D, w_cat=0.3, region_boost=0.8)),
        ("cbu=1.0 reg=0.8", dict(D, cat_boost_user=1.0, region_boost=0.8)),
    ]

    for name, kw in configs:
        t1 = time.time()
        preds = rank_requests_v2(model, val, uf, args.tag, **kw)
        m = evaluate(preds, new_labels, next_labels)
        ndcg_all = ndcg_at_k(preds, labels, 10)
        print(f"{name}: NEW ndcg={m['ndcg@10']:.5f} hit={m['hit@10']:.4f} "
              f"next={m['next_hit@10']:.4f} | old ndcg={ndcg_all:.5f} "
              f"({time.time() - t1:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
