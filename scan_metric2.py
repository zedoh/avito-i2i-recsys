"""Гипотеза: окно = 24ч после anchor_view_offset_us запроса; релевантные =
first_text_message юзера в этом окне (допустимые по microcat/region)."""
import math
import sys

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"C:\Users\User\Downloads\avito"
HOUR = 3600 * 1_000_000
WIN = 24 * HOUR

hist = pl.read_parquet(rf"{ROOT}\data\extracted\history.parquet",
                       columns=["user_id", "item_id", "event_type", "event_time_offset_us"])
cat = pl.read_parquet(rf"{ROOT}\data\extracted\catalog.parquet")
reqs = pl.read_parquet(rf"{ROOT}\data\extracted\requests.parquet")
ans = pl.read_csv(rf"{ROOT}\answer_prev.csv")
pred = {r: [int(x) for x in s.split()] for r, s in zip(ans["request_id"].to_list(), ans["item_ids"].to_list())}

reqs = reqs.join(cat.rename({"microcat_id": "a_mc", "region_id": "a_reg"}),
                 left_on="anchor_item_id", right_on="item_id", how="left")
msgs = hist.filter(pl.col("event_type") == "first_text_message").join(
    cat.rename({"microcat_id": "m_mc", "region_id": "m_reg"}), on="item_id", how="left")

j = reqs.select(["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us",
                 "a_mc", "a_reg"]).join(msgs, on="user_id")
j = j.filter(
    (pl.col("event_time_offset_us") > pl.col("anchor_view_offset_us"))
    & (pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us") + WIN)
)
j_all = j.select(["request_id", "item_id"]).unique()
j_ok = j.filter((pl.col("m_mc") == pl.col("a_mc")) & (pl.col("m_reg") == pl.col("a_reg"))
                & (pl.col("item_id") != pl.col("anchor_item_id")))
# ранее написал этому продавцу до момента запроса — недопустим
prev_pair = reqs.select(["request_id", "user_id", "anchor_view_offset_us"]).join(
    msgs.select(["user_id", "item_id", "event_time_offset_us"]), on="user_id")
prev_pair = prev_pair.filter(pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us")) \
    .select(["request_id", pl.col("item_id").alias("pitem")]).unique()
j_ok = j_ok.join(prev_pair, left_on=["request_id", "item_id"],
                 right_on=["request_id", "pitem"], how="anti")


def relmap(j):
    rel = {}
    for rid, it in zip(j["request_id"].to_list(), j["item_id"].to_list()):
        rel.setdefault(rid, set()).add(it)
    return rel


def ndcg(rel):
    nd = []
    for r in reqs["request_id"].to_list():
        top = pred.get(r, [])[:10]
        rs = rel.get(r)
        if not rs:
            nd.append(0.0)
            continue
        dcg = sum(1.0 / math.log2(i + 2) for i, b in enumerate(top) if b in rs)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, len(rs))))
        nd.append(dcg / idcg)
    return np.mean(nd), len([x for x in nd if x > 0])


for name, jj in [("all msgs in per-query 24h window", j_all), ("allowed only", j_ok)]:
    r = relmap(jj)
    m, nz = ndcg(r)
    print(f"{name}: queries with R_q={len(r)}  NDCG={m:.5f}  nz={nz}")
print("platform: 0.00775 for this answer")
