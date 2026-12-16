"""Финальный ответ под правила платформы (NDCG@10 по first_text_message).

Допустимые кандидаты для запроса (u, a, t):
  - та же microcat и тот же регион, что у якоря a (catalog.parquet);
  - не сам якорь;
  - юзер НИКОГДА не писал продавцу по этому айтему (first_text_message
    в любом месте выданной истории).
Скоринг: rec_sum = sum(exp(t / 24h)) по событиям юзера с айтемом,
фавориты (x3), i2i-сходство с якорем (x0.15). Популярность — только
источник кандидатов (вес 0).

    python make_answer_v2.py --tag final
    python make_answer_v2.py --tag final --requests requests_extra.parquet --out answer_extra.csv
"""
import argparse

import numpy as np
import polars as pl

from src.config import DATA_DIR, OUT_DIR, ANSWER_DIR

HOUR_US = 3600 * 1_000_000

# веса (из псевдо-валидации)
W_REC = 1.0
W_FAV = 3.0
W_SIM = 0.15
W_POP = 0.0
TAU = 24 * HOUR_US
TOP = 10


def build_chunk(reqs, hist, cat, i2i, messaged, h, popn_named):
    """Один чанк запросов -> dict request_id -> [item_ids]."""
    reqs = reqs.join(cat.rename({"microcat_id": "a_mc", "region_id": "a_reg"}),
                     left_on="anchor_item_id", right_on="item_id", how="left")

    # --- пул A: события юзера по айтемам той же mc+region ---
    a = reqs.select(["request_id", "user_id", "anchor_item_id", "a_mc", "a_reg"]).join(
        h.select(["user_id", "item_id", "event_type", "event_time_offset_us", "c_mc", "c_reg"]),
        on="user_id")
    a = a.filter((pl.col("c_mc") == pl.col("a_mc")) & (pl.col("c_reg") == pl.col("a_reg")) &
                 (pl.col("item_id") != pl.col("anchor_item_id")))
    a = a.join(messaged.rename({"item_id": "mi"}), left_on=["user_id", "item_id"],
               right_on=["user_id", "mi"], how="anti")

    # rec_sum = сумма exp(t/TAU) по всем событиям юзера с айтемом
    # (свежесть + частота в одном сигнале)
    a = a.with_columns(pl.Series("ew", np.exp(a["event_time_offset_us"].to_numpy() / TAU)))
    agg = a.group_by(["request_id", "item_id"]).agg(
        pl.col("ew").sum().alias("rec_w"),
        pl.col("event_type").filter(pl.col("event_type") == "favorite").len().alias("n_fav"),
    )
    agg = agg.select(["request_id", "item_id", "rec_w", "n_fav"])

    # --- пул B: i2i-соседи якоря ---
    nb = i2i.select([pl.col("item_a").alias("anchor_item_id"),
                     pl.col("item_b").alias("item_id"), "sim"])
    b = reqs.select(["request_id", "user_id", "anchor_item_id", "a_mc", "a_reg"]).join(
        nb, on="anchor_item_id")
    b = b.join(cat.rename({"microcat_id": "x_mc", "region_id": "x_reg"}), on="item_id", how="left")
    b = b.filter((pl.col("x_mc") == pl.col("a_mc")) & (pl.col("x_reg") == pl.col("a_reg")) &
                 (pl.col("item_id") != pl.col("anchor_item_id")))
    b = b.join(messaged.rename({"item_id": "mi2"}), left_on=["user_id", "item_id"],
               right_on=["user_id", "mi2"], how="anti")
    b = b.select(["request_id", "item_id", "sim"])
    b = b.with_columns((pl.col("sim") / pl.col("sim").max().over("request_id")).alias("sim_n"))

    # --- пул C: популярные айтемы в (mc, region) ---
    c = reqs.select(["request_id", "user_id", "anchor_item_id", "a_mc", "a_reg"]) \
        .join(popn_named, on=["a_mc", "a_reg"])
    c = c.filter(pl.col("item_id") != pl.col("anchor_item_id"))
    c = c.join(messaged.rename({"item_id": "mi3"}), left_on=["user_id", "item_id"],
               right_on=["user_id", "mi3"], how="anti")
    c = c.select(["request_id", "item_id", "pop"])
    c = c.with_columns((pl.col("pop") / pl.col("pop").max().over("request_id")).alias("pop_n"))

    # --- объединяем пулы ---
    allc = agg.join(b, on=["request_id", "item_id"], how="full", coalesce=True) \
              .join(c, on=["request_id", "item_id"], how="full", coalesce=True)
    for col in ["rec_w", "n_fav", "sim_n", "pop_n"]:
        allc = allc.with_columns(pl.col(col).fill_null(0.0))

    allc = allc.with_columns(
        (W_REC * pl.col("rec_w") + W_FAV * pl.col("n_fav")
         + W_SIM * pl.col("sim_n") + W_POP * pl.col("pop_n")).alias("score"))
    allc = allc.with_columns(pl.col("score").round(9))
    allc = allc.sort(["request_id", "score", "item_id"], descending=[False, True, False])
    top = allc.group_by("request_id", maintain_order=True).head(TOP)

    out: dict = {}
    for rid, it in zip(top["request_id"].to_list(), top["item_id"].to_list()):
        out.setdefault(rid, []).append(int(it))

    # добивка коротких строк: любые допустимые айтемы из каталога той же (mc,region)
    short = [rid for rid in reqs["request_id"].to_list() if len(out.get(rid, [])) < TOP]
    if short:
        sr = reqs.filter(pl.col("request_id").is_in(short)).select(
            ["request_id", "user_id", "anchor_item_id", "a_mc", "a_reg"])
        fc = sr.join(cat.rename({"microcat_id": "a_mc", "region_id": "a_reg"}),
                     on=["a_mc", "a_reg"])
        fc = fc.filter(pl.col("item_id") != pl.col("anchor_item_id"))
        fc = fc.join(messaged.rename({"item_id": "mif"}), left_on=["user_id", "item_id"],
                     right_on=["user_id", "mif"], how="anti")
        fc = fc.sort(["request_id", "item_id"])
        for rid, it in zip(fc["request_id"].to_list(), fc["item_id"].to_list()):
            cur = out.setdefault(rid, [])
            if int(it) not in cur and len(cur) < TOP:
                cur.append(int(it))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    ap.add_argument("--requests", default="requests.parquet")
    ap.add_argument("--out", default="answer.csv")
    ap.add_argument("--chunk", type=int, default=100_000)
    args = ap.parse_args()

    hist = pl.read_parquet(DATA_DIR / "history.parquet")
    cat = pl.read_parquet(DATA_DIR / "catalog.parquet")
    reqs_all = pl.read_parquet(DATA_DIR / args.requests)
    i2i = pl.read_parquet(OUT_DIR / f"i2i_{args.tag}.parquet")
    print("loaded, requests:", reqs_all.height, flush=True)

    messaged = hist.filter(pl.col("event_type") == "first_text_message") \
        .select(["user_id", "item_id"]).unique()
    h = hist.join(cat.rename({"microcat_id": "c_mc", "region_id": "c_reg"}),
                  on="item_id", how="left")

    # популярные в (mc,region): топ-50 по просмотрам
    pop = h.filter(pl.col("event_type") == "view").group_by(["c_mc", "c_reg", "item_id"]) \
        .len().rename({"len": "pop"})
    pop = pop.sort(["c_mc", "c_reg", "pop", "item_id"],
                   descending=[False, False, True, False])
    popn = pop.group_by(["c_mc", "c_reg"], maintain_order=True).head(50) \
        .rename({"c_mc": "a_mc", "c_reg": "a_reg"})
    print("pop pool built", flush=True)

    out_all: dict = {}
    n = reqs_all.height
    for start in range(0, n, args.chunk):
        ch = reqs_all.slice(start, args.chunk)
        o = build_chunk(ch, hist, cat, i2i, messaged, h, popn)
        out_all.update(o)
        print(f"chunk {start}..{start + ch.height}: {len(o)} preds", flush=True)

    rows = []
    n_short = 0
    for rid in reqs_all["request_id"].to_list():
        items = out_all.get(rid, [])[:TOP]
        if len(items) < TOP:
            n_short += 1
        rows.append((rid, " ".join(str(x) for x in items)))
    df = pl.DataFrame(rows, schema=["request_id", "item_ids"], orient="row")
    df.write_csv(ANSWER_DIR / args.out)
    print("wrote", args.out, df.height, "short rows:", n_short, flush=True)


if __name__ == "__main__":
    main()
