"""NDCG на requests_extra с фильтром допустимых (cutoff -6h)."""
import math
import sys

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"C:\Users\User\Downloads\avito"
HOUR = 3600 * 1_000_000
cutoff = -21600000000
win_end = cutoff + 24 * HOUR

hist = pl.read_parquet(rf"{ROOT}\data\extracted\history.parquet",
                       columns=["user_id", "item_id", "event_type", "event_time_offset_us"])
cat = pl.read_parquet(rf"{ROOT}\data\extracted\catalog.parquet")
reqs = pl.read_parquet(rf"{ROOT}\data\extracted\requests_extra.parquet")
ans = pl.read_csv(rf"{ROOT}\answer_extra.csv")
print("extra answer rows:", ans.height, "req rows:", reqs.height, flush=True)

pred = {r: [int(x) for x in s.split()] for r, s in zip(ans["request_id"].to_list(), ans["item_ids"].to_list())}
reqs = reqs.join(cat.rename({"microcat_id": "a_mc", "region_id": "a_reg"}),
                 left_on="anchor_item_id", right_on="item_id", how="left")
msgs = hist.filter((pl.col("event_type") == "first_text_message") &
                   (pl.col("event_time_offset_us") > cutoff) &
                   (pl.col("event_time_offset_us") <= win_end))
msgs = msgs.join(cat.rename({"microcat_id": "m_mc", "region_id": "m_reg"}),
                 on="item_id", how="left")
prev = hist.filter((pl.col("event_type") == "first_text_message") &
                   (pl.col("event_time_offset_us") <= cutoff)).select(["user_id", "item_id"]).unique()

j = reqs.select(["request_id", "user_id", "anchor_item_id", "a_mc", "a_reg"]).join(
    msgs.select(["user_id", "item_id", "m_mc", "m_reg"]), on="user_id")
j = j.filter((pl.col("m_mc") == pl.col("a_mc")) & (pl.col("m_reg") == pl.col("a_reg")) &
             (pl.col("item_id") != pl.col("anchor_item_id")))
j = j.join(prev.rename({"item_id": "prev_item"}),
           left_on=["user_id", "item_id"], right_on=["user_id", "prev_item"], how="anti")
rel = {}
for rid, it in zip(j["request_id"].to_list(), j["item_id"].to_list()):
    rel.setdefault(rid, set()).add(it)
print("queries with R_q:", len(rel), "of", reqs.height, flush=True)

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
print("NDCG@10 (extra, all queries): %.5f" % np.mean(nd))
nd2 = [x for x in nd if x > 0]
print("queries with NDCG>0:", len(nd2), "mean over them: %.5f" % (np.mean(nd2) if nd2 else 0))
