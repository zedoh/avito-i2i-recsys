"""Локальная реализация платформенной метрики NDCG@10.

R_q = допустимые объявления, по которым покупатель впервые написал
продавцу в течение 24 часов после общего момента отсечения.
Допустимые: та же микрокатегория и регион, что у якоря; не якорь;
пользователь ещё не писал по ним продавцу.
"""
import sys

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"C:\Users\User\Downloads\avito"
cutoff = -21600000000
win_end = cutoff + 24 * 3600 * 1_000_000

hist = pl.read_parquet(rf"{ROOT}\data\extracted\history.parquet",
                       columns=["user_id", "item_id", "event_type", "event_time_offset_us"])
cat = pl.read_parquet(rf"{ROOT}\data\extracted\catalog.parquet")
reqs = pl.read_parquet(rf"{ROOT}\data\extracted\requests.parquet")
print("loaded", flush=True)

# мета якоря
reqs = reqs.join(cat.rename({"microcat_id": "a_mc", "region_id": "a_reg"}),
                 left_on="anchor_item_id", right_on="item_id", how="left")
print("anchor without meta:", reqs.filter(pl.col("a_mc").is_null()).height)

# все сообщения в окне
msgs = hist.filter(
    (pl.col("event_type") == "first_text_message")
    & (pl.col("event_time_offset_us") > cutoff)
    & (pl.col("event_time_offset_us") <= win_end)
)
# ранее писал (до cutoff) — такие айтемы недопустимы
prev_msg = hist.filter(
    (pl.col("event_type") == "first_text_message")
    & (pl.col("event_time_offset_us") <= cutoff)
).select(["user_id", "item_id"]).unique()
print("window msgs:", msgs.height, "prev msgs:", prev_msg.height)

# допустимые мета для сообщений: microcat/region
msgs = msgs.join(cat.rename({"microcat_id": "m_mc", "region_id": "m_reg"}),
                 on="item_id", how="left")
print("msgs without catalog meta:", msgs.filter(pl.col("m_mc").is_null()).height)

# для каждого запроса считаем R_q
# join requests с msgs по user_id, фильтруем условия допустимости
j = reqs.select(["request_id", "user_id", "anchor_item_id", "a_mc", "a_reg"]).join(
    msgs.select(["user_id", "item_id", "m_mc", "m_reg"]), on="user_id")
j = j.filter(
    (pl.col("m_mc") == pl.col("a_mc"))
    & (pl.col("m_reg") == pl.col("a_reg"))
    & (pl.col("item_id") != pl.col("anchor_item_id"))
)
j = j.join(prev_msg.rename({"item_id": "prev_item"}),
           left_on=["user_id", "item_id"], right_on=["user_id", "prev_item"],
           how="anti")
print("requests with non-empty R_q:", j["request_id"].n_unique(), "/", reqs.height)
sizes = j.group_by("request_id").len()["len"]
print("R_q size distribution:", sizes.describe())

# NDCG@10 для ответа
ans = pl.read_csv(sys.argv[1] if len(sys.argv) > 1 else rf"{ROOT}\answer.csv")
pred = {r: [int(x) for x in s.split()] for r, s in zip(ans["request_id"].to_list(), ans["item_ids"].to_list())}
rel = {}
for rid, it in zip(j["request_id"].to_list(), j["item_id"].to_list()):
    rel.setdefault(rid, set()).add(it)

import math
ndcgs = []
for r in reqs["request_id"].to_list():
    top = pred.get(r, [])[:10]
    rs = rel.get(r, set())
    dcg = sum(1.0 / math.log2(i + 2) for i, b in enumerate(top) if b in rs)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, len(rs)))) if rs else 0.0
    ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

nd = np.array(ndcgs)
print("NDCG@10 mean over all requests: %.5f" % nd.mean())
nz = nd[nd > 0]
print("requests with NDCG>0:", len(nz), "mean over them: %.5f" % (nz.mean() if len(nz) else 0))
print("platform said: 0.00775 (prev answer), 0.00651 (answer before markov)")
