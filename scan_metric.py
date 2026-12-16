"""Скан гипотез о платформенной метрике."""
import math
import sys

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"C:\Users\User\Downloads\avito"
HOUR = 3600 * 1_000_000

hist = pl.read_parquet(rf"{ROOT}\data\extracted\history.parquet")
cat = pl.read_parquet(rf"{ROOT}\data\extracted\catalog.parquet")
reqs = pl.read_parquet(rf"{ROOT}\data\extracted\requests.parquet")
ans = pl.read_csv(rf"{ROOT}\answer_prev.csv")
pred = {r: [int(x) for x in s.split()] for r, s in zip(ans["request_id"].to_list(), ans["item_ids"].to_list())}

print("hist cols:", hist.columns)
print(hist.head(2))
# event-level meta сравним с каталогом
m = hist.filter(pl.col("event_type") == "first_text_message").head(5)
print(m.select(["item_id", "microcat_id", "region_id"]).join(cat, on="item_id", how="left", suffix="_cat"))

reqs = reqs.join(cat.rename({"microcat_id": "a_mc", "region_id": "a_reg"}),
                 left_on="anchor_item_id", right_on="item_id", how="left")
msgs = hist.filter(pl.col("event_type") == "first_text_message")
msgs = msgs.join(cat.rename({"microcat_id": "m_mc", "region_id": "m_reg"}),
                 on="item_id", how="left")


def ndcg(pred, rel):
    tot = 0.0
    for r, top in pred.items():
        rs = rel.get(r)
        if not rs:
            continue
        dcg = sum(1.0 / math.log2(i + 2) for i, b in enumerate(top[:10]) if b in rs)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, len(rs))))
        tot += dcg / idcg
    return tot / len(pred)


for T in [-6 * HOUR, -12 * HOUR, -24 * HOUR, -36 * HOUR, -48 * HOUR, -72 * HOUR, -96 * HOUR, -7 * 24 * HOUR]:
    w = msgs.filter((pl.col("event_time_offset_us") > T) &
                    (pl.col("event_time_offset_us") <= T + 24 * HOUR))
    prev = msgs.filter(pl.col("event_time_offset_us") <= T).select(["user_id", "item_id"]).unique()
    j = reqs.select(["request_id", "user_id", "anchor_item_id", "a_mc", "a_reg"]).join(
        w.select(["user_id", "item_id", "m_mc", "m_reg"]), on="user_id")
    j = j.filter((pl.col("m_mc") == pl.col("a_mc")) & (pl.col("m_reg") == pl.col("a_reg")) &
                 (pl.col("item_id") != pl.col("anchor_item_id")))
    rel = {}
    for rid, it in zip(j["request_id"].to_list(), j["item_id"].to_list()):
        rel.setdefault(rid, set()).add(it)
    v = ndcg(pred, rel)
    print(f"T={T // HOUR:>4}h  in-window msgs={w.height:>7}  queries with R_q={len(rel):>5}  "
          f"NDCG={v:.5f}")
print("platform: 0.00651 (before), 0.00775 (markov)")
