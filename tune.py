"""Быстрый тюнинг гиперпараметров: всё в одном процессе.

    python tune.py --tag train [--n 5000]

В отличие от experiments.py: история/валидация/лейблы/фичи считаются один раз,
а все конфигурации ранжируются по уже загруженным в память фреймам модели.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src import data as d
from src.config import (
    OUT_DIR, DAY, W_ANCHOR, W_USER, W_CAT, EXCLUDE_SEEN, USE_INCOMING,
    W_INCOMING, CAT_BOOST, REGION_BOOST, CAT_BOOST_USER,
)
from src.ranking import (
    Model, build_user_features, merge_user_features, rank_requests_v2,
)
from src.validate import (
    make_validation_set, compute_labels, compute_next_labels, evaluate,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=None,
                    help="лимит валидационных запросов (для быстрой проверки)")
    args = ap.parse_args()

    t0 = time.time()
    hist = d.load_history()
    tmax = int(hist["event_time_offset_us"].max())
    val = make_validation_set(hist, tmax)
    if args.n:
        val = val.head(args.n)
    labels = compute_labels(hist, val, tmax)
    next_labels = compute_next_labels(hist, val, tmax)
    model = Model(args.tag)
    uf24 = build_user_features(hist, val)
    uf_fav7 = build_user_features(hist, val, window_us=7 * DAY, tau=2 * DAY,
                                  event_type_id=1, max_items=10)
    uf = merge_user_features(uf24, uf_fav7)
    print(f"setup {time.time() - t0:.0f}s: val={val.height} "
          f"with_labels={sum(1 for v in labels.values() if v)}", flush=True)

    base = dict(w_anchor=W_ANCHOR, w_user=W_USER, w_cat=W_CAT,
                exclude_seen=EXCLUDE_SEEN, use_incoming=USE_INCOMING,
                w_incoming=W_INCOMING, cat_boost=CAT_BOOST,
                region_boost=REGION_BOOST, cat_boost_user=CAT_BOOST_USER)
    D = dict(base, seen_pairs=None, use_incoming=True,
             cat_boost=1.5, w_user=1.0, w_cat=0.0)
    configs = [
        ("base: config defaults", dict(base)),
        ("r4: fav7d wu=1 wc=0", dict(D)),
        ("wu=0.5", dict(D, w_user=0.5)),
        ("wu=1.5", dict(D, w_user=1.5)),
        ("cbu=0.4", dict(D, cat_boost_user=0.4)),
        ("cbu=0.5", dict(D, cat_boost_user=0.5)),
        ("cbu=0.6", dict(D, cat_boost_user=0.6)),
        ("cbu=0.8", dict(D, cat_boost_user=0.8)),
        ("cbu=1.0", dict(D, cat_boost_user=1.0)),
        ("cbu=1.2", dict(D, cat_boost_user=1.2)),
        ("cbu=0.5+wu=1.5", dict(D, cat_boost_user=0.5, w_user=1.5)),
        ("cbu=0.5+winc=0.8", dict(D, cat_boost_user=0.5, w_incoming=0.8)),
        ("cbu=0.5+wc=0.05", dict(D, cat_boost_user=0.5, w_cat=0.05)),
        ("cbu=0.5+cb=2.0", dict(D, cat_boost_user=0.5, cat_boost=2.0)),
        ("cbu=0.5+cb=2.5", dict(D, cat_boost_user=0.5, cat_boost=2.5)),
        ("reg=0.3", dict(D, region_boost=0.3)),
        ("reg=0.5", dict(D, region_boost=0.5)),
        ("cbu=0.5+reg=0.3", dict(D, cat_boost_user=0.5, region_boost=0.3)),
        ("cbu=0.8+reg=0.3", dict(D, cat_boost_user=0.8, region_boost=0.3)),
        ("cbu=1.0+reg=0.3", dict(D, cat_boost_user=1.0, region_boost=0.3)),
        ("cbu=0.8+reg=0.5", dict(D, cat_boost_user=0.8, region_boost=0.5)),
        ("cbu=0.5+reg=0.3+wc=0.05", dict(D, cat_boost_user=0.5, region_boost=0.3,
                                         w_cat=0.05)),
    ]

    header = ("name", "hit@10", "w_recall@10", "next_hit@10",
              "hit@10_strong", "hit@10_views", "coverage", "sec")
    print(" | ".join(header), flush=True)
    rows = []
    for name, kw in configs:
        t1 = time.time()
        preds = rank_requests_v2(model, val, uf, args.tag, **kw)
        m = evaluate(preds, labels, next_labels)
        dt = time.time() - t1
        rows.append((name, m["hit@10"], m["w_recall@10"], m["next_hit@10"],
                     m["hit@10_strong"], m["hit@10_views"], m["coverage"], dt))
        print(f"{name} | {m['hit@10']:.4f} | {m['w_recall@10']:.4f} | "
              f"{m['next_hit@10']:.4f} | {m['hit@10_strong']:.4f} | "
              f"{m['hit@10_views']:.4f} | {m['coverage']:.4f} | {dt:.0f}",
              flush=True)

    best = max(rows, key=lambda r: r[2])  # по weighted recall@10
    print(f"\nBEST (w_recall): {best[0]} hit={best[1]:.4f} "
          f"wrecall={best[2]:.4f} next={best[3]:.4f}", flush=True)
    best_next = max(rows, key=lambda r: r[3])
    print(f"BEST (next_hit): {best_next[0]} hit={best_next[1]:.4f} "
          f"wrecall={best_next[2]:.4f} next={best_next[3]:.4f}", flush=True)

    out = Path("results")
    out.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    with open(out / f"tune_{stamp}.txt", "w", encoding="utf-8") as f:
        f.write(" | ".join(header) + "\n")
        for r in rows:
            f.write(" | ".join(str(x) if not isinstance(x, float) or i == 7
                               else f"{x:.4f}"
                               for i, x in enumerate(r)) + "\n")
    with open(out / "best_config.json", "w", encoding="utf-8") as f:
        json.dump({"name": best[0], "kw": configs[[c[0] for c in configs].index(best[0])][1]},
                  f, indent=2, ensure_ascii=False)
    print(f"saved: {out / f'tune_{stamp}.txt'}", flush=True)


if __name__ == "__main__":
    main()
