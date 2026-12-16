"""Основной пайплайн.

    python main.py build --tag train --cutoff <us>   # построить артефакты модели
    python main.py validate --tag train              # валидация на последних днях
    python main.py predict --tag final               # answer.csv + answer_extra.csv

Всё детерминировано: фиксированный seed, никаких случайных операций в проде.
"""
import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import polars as pl

from src import data as d
from src.config import (
    OUT_DIR, ANSWER_DIR, VAL_DAYS, DAY, US, N_CAND_CAT, SEED,
    W_ANCHOR, W_USER, W_CAT, EXCLUDE_SEEN, EXCLUDE_CONTACTS_ONLY,
    USE_INCOMING, W_INCOMING,
    CAT_BOOST, REGION_BOOST, CAT_BOOST_USER, PRED_CHUNK,
)
from src.i2i import build_i2i
from src.ranking import (
    Model, build_user_features, merge_user_features, rank_requests_v2,
)
from src.validate import (
    make_validation_set, compute_labels, compute_next_labels, evaluate,
)

TMIN_REQUESTS = -21_600_000_000  # -6 часов: минимум времени якоря в requests


def build_cat_pop(hist: pl.DataFrame, cutoff_us: int, tag: str) -> None:
    """Недавняя популярность айтема внутри микрокатегории (норм. в [0,1]).

    Только события за 3 дня до cutoff — это то, что реально доступно в проде
    на момент инференса.
    """
    h = hist.filter(
        (pl.col("event_time_offset_us") < cutoff_us)
        & (pl.col("event_time_offset_us") >= cutoff_us - 3 * DAY)
    )
    sc = (h.group_by(["microcat_id", "item_id"])
          .agg(pl.col("w").sum().alias("score"))
          .sort(["microcat_id", "score"], descending=[False, True]))
    sc = sc.with_columns(
        (pl.col("score") / pl.col("score").max().over("microcat_id")).alias("score_norm")
    )
    top = sc.group_by("microcat_id", maintain_order=True).head(N_CAND_CAT * 4)
    top.select(["microcat_id", "item_id", pl.col("score_norm").alias("score")]) \
        .write_parquet(OUT_DIR / f"cat_pop_{tag}.parquet")


def build_meta(hist: pl.DataFrame) -> None:
    """Статичная мета айтемов (каталог + добивка из истории)."""
    cat = d.load_catalog()
    meta = d.build_item_meta(hist, cat)
    meta.write_parquet(OUT_DIR / "meta.parquet")


def cmd_build(tag: str, cutoff_us: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hist = d.load_history()
    print("building meta...")
    build_meta(hist)
    print("building i2i...")
    build_i2i(hist, cutoff_us, tag)
    print("building cat pop...")
    build_cat_pop(hist, cutoff_us, tag)


def load_seen(hist: pl.DataFrame, users: set[int]) -> dict:
    """Айтемы, которые юзер уже видел (любое время)."""
    h = hist.filter(pl.col("user_id").is_in(users)).select(["user_id", "item_id"])
    out: dict = {}
    for u, items in h.group_by("user_id").agg(pl.col("item_id")).iter_rows():
        out[int(u)] = np.unique(np.asarray(items, dtype=np.int64))
    return out


def build_seen_by_request(hist: pl.DataFrame, requests: pl.DataFrame,
                          window_us: int | None = None,
                          contacts_only: bool = False) -> pl.DataFrame:
    """(request_id, item_id) — айтемы, которые юзер видел ДО времени запроса.

    Важно: только события раньше anchor_view_offset_us, иначе вычистим лейблы.
    window_us ограничивает окно памяти (None — всё время до запроса).
    contacts_only — только favorite/message (просмотры не считаем контактом).
    """
    reqs = requests.select(["request_id", "user_id", "anchor_view_offset_us"])
    users = set(requests["user_id"].unique().to_list())
    t_min = int(reqs["anchor_view_offset_us"].min())
    t_max = int(reqs["anchor_view_offset_us"].max())
    # события после самого позднего якоря не могут быть "увиденными раньше"
    cond = pl.col("user_id").is_in(users) & (pl.col("event_time_offset_us") < t_max)
    if window_us is not None:
        cond = cond & (pl.col("event_time_offset_us") >= t_min - window_us)
    cols = ["user_id", "item_id", "event_time_offset_us"]
    if contacts_only:
        cols.append("event_type_id")
    h = hist.filter(cond).select(cols)
    if contacts_only:
        h = h.filter(pl.col("event_type_id") != 0)
    j = h.join(reqs, on="user_id")
    j = j.filter(pl.col("event_time_offset_us") < pl.col("anchor_view_offset_us"))
    if window_us is not None:
        j = j.filter(pl.col("event_time_offset_us")
                     >= pl.col("anchor_view_offset_us") - window_us)
    return j.select(["request_id", "item_id"]).unique()


def cmd_validate(tag: str) -> None:
    hist = d.load_history()
    tmax = int(hist["event_time_offset_us"].max())
    val = make_validation_set(hist, tmax)
    print(f"validation requests: {val.height}")
    labels = compute_labels(hist, val, tmax)
    print(f"requests with labels: {sum(1 for v in labels.values() if v)}")

    model = Model(tag)
    seen_pairs = (build_seen_by_request(hist, val,
                                        contacts_only=EXCLUDE_CONTACTS_ONLY)
                  if EXCLUDE_SEEN else None)
    user_feats = build_user_feats(hist, val)
    preds = rank_requests_v2(
        model, val, user_feats, tag, seen_pairs,
        w_anchor=W_ANCHOR, w_user=W_USER, w_cat=W_CAT,
        exclude_seen=EXCLUDE_SEEN, use_incoming=USE_INCOMING,
        w_incoming=W_INCOMING, cat_boost=CAT_BOOST,
        region_boost=REGION_BOOST, cat_boost_user=CAT_BOOST_USER)
    metrics = evaluate(preds, labels, compute_next_labels(hist, val, tmax))
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")


def write_answer(preds: dict, requests: pl.DataFrame, out_path: Path) -> None:
    rows = []
    for row in requests.iter_rows(named=True):
        rid = row["request_id"]
        items = preds.get(rid, [])
        rows.append((rid, " ".join(str(x) for x in items)))
    df = pl.DataFrame(rows, schema=["request_id", "item_ids"], orient="row")
    df.write_csv(out_path)
    print(f"wrote {out_path} ({df.height} rows)")


def build_user_feats(hist_win: pl.DataFrame, requests: pl.DataFrame) -> dict:
    """Сводные юзер-фичи: события за 24ч + фавориты за 7 дней."""
    uf24 = build_user_features(hist_win, requests)
    uf_fav7 = build_user_features(hist_win, requests, window_us=7 * DAY, tau=2 * DAY,
                                  event_type_id=1, max_items=10)
    return merge_user_features(uf24, uf_fav7)


def cmd_predict(tag: str) -> None:
    hist = d.load_history()
    req = d.load_requests(extra=False)
    reqx = d.load_requests(extra=True)

    model = Model(tag)
    # история юзера до запроса: только нужные юзера и окно 7 дней до min(t)
    req_users = set(req["user_id"].to_list()) | set(reqx["user_id"].to_list())
    t_min = min(req["anchor_view_offset_us"].min(), reqx["anchor_view_offset_us"].min())
    hist_win = hist.filter(
        (pl.col("user_id").is_in(req_users))
        & (pl.col("event_time_offset_us") >= t_min - 7 * DAY)
    )
    for requests, out_name in ((req, "answer.csv"), (reqx, "answer_extra.csv")):
        preds: dict = {}
        n_chunks = (requests.height + PRED_CHUNK - 1) // PRED_CHUNK
        for ci in range(n_chunks):
            chunk = requests.slice(ci * PRED_CHUNK, PRED_CHUNK)
            # seen-пары считаем для чанка: join всей истории с миллионами
            # запросов раздувает память, а по частям — нет
            seen_pairs = (build_seen_by_request(hist, chunk,
                                                contacts_only=EXCLUDE_CONTACTS_ONLY)
                          if EXCLUDE_SEEN else None)
            user_feats = build_user_feats(hist_win, chunk)
            preds.update(rank_requests_v2(
                model, chunk, user_feats, tag, seen_pairs,
                w_anchor=W_ANCHOR, w_user=W_USER, w_cat=W_CAT,
                exclude_seen=EXCLUDE_SEEN, use_incoming=USE_INCOMING,
                w_incoming=W_INCOMING, cat_boost=CAT_BOOST,
                region_boost=REGION_BOOST, cat_boost_user=CAT_BOOST_USER))
            print(f"  {out_name}: chunk {ci + 1}/{n_chunks} done", flush=True)
        write_answer(preds, requests, ANSWER_DIR / out_name)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--tag", required=True)
    b.add_argument("--cutoff", type=int, required=True)
    v = sub.add_parser("validate")
    v.add_argument("--tag", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--tag", required=True)
    args = ap.parse_args()

    if args.cmd == "build":
        cmd_build(args.tag, args.cutoff)
    elif args.cmd == "validate":
        cmd_validate(args.tag)
    elif args.cmd == "predict":
        cmd_predict(args.tag)


if __name__ == "__main__":
    main()
