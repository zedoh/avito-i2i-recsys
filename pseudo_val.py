"""Псевдо-валидация под правило платформы:
- запросы: view-события до искусственного отсечения T (как requests.parquet);
- допустимые: та же microcat+region (каталог), не якорь, юзер не писал по ним
  first_text_message в истории до T;
- релевантные: first_text_message в (T, T+24h].
"""
import math
import sys

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"C:\Users\User\Downloads\avito"
HOUR = 3600 * 1_000_000
T = -24 * HOUR
NPSEUDO = 30000

h = pl.read_parquet(rf"{ROOT}\data\extracted\history.parquet")
cat = pl.read_parquet(rf"{ROOT}\data\extracted\catalog.parquet")
print("loaded", flush=True)

# псевдо-запросы: view-события в (T-6h, T]
views = h.filter((pl.col("event_type") == "view") &
                 (pl.col("event_time_offset_us") <= T) &
                 (pl.col("event_time_offset_us") > T - 6 * HOUR))
views = views.select(["user_id", "item_id", "event_time_offset_us"]).sample(
    n=min(NPSEUDO, views.height), seed=42)
views = views.rename({"item_id": "anchor_item_id", "event_time_offset_us": "anchor_t"})
views = views.with_row_index("qi")
print("pseudo queries:", views.height, flush=True)

views = views.join(cat.rename({"microcat_id": "a_mc", "region_id": "a_reg"}),
                   left_on="anchor_item_id", right_on="item_id", how="left")

# сообщения в окне (T, T+24h]
msgs = h.filter((pl.col("event_type") == "first_text_message") &
                (pl.col("event_time_offset_us") > T) &
                (pl.col("event_time_offset_us") <= T + 24 * HOUR))
msgs = msgs.join(cat.rename({"microcat_id": "m_mc", "region_id": "m_reg"}), on="item_id", how="left")
print("window messages:", msgs.height, flush=True)

# R_q
j = views.select(["qi", "user_id", "anchor_item_id", "a_mc", "a_reg"]).join(
    msgs.select(["user_id", "item_id", "m_mc", "m_reg"]), on="user_id")
j = j.filter((pl.col("m_mc") == pl.col("a_mc")) & (pl.col("m_reg") == pl.col("a_reg")) &
             (pl.col("item_id") != pl.col("anchor_item_id")))
# исключаем то, о чём юзер уже писал до T
prev = h.filter((pl.col("event_type") == "first_text_message") &
                (pl.col("event_time_offset_us") <= T)).select(["user_id", "item_id"]).unique()
j = j.join(prev.rename({"item_id": "pit"}), left_on=["user_id", "item_id"],
           right_on=["user_id", "pit"], how="anti")
rel = {}
for qi, it in zip(j["qi"].to_list(), j["item_id"].to_list()):
    rel.setdefault(qi, set()).add(it)
print("queries with R_q:", len(rel), "of", views.height, flush=True)
sizes = [len(v) for v in rel.values()]
print("R_q size: min %d max %d mean %.2f" % (min(sizes), max(sizes), np.mean(sizes)))


def eval_pred(preds: dict, name: str):
    nd = []
    for qi in views["qi"].to_list():
        top = preds.get(qi, [])[:10]
        rs = rel.get(qi)
        if not rs:
            nd.append(0.0)
            continue
        dcg = sum(1.0 / math.log2(i + 2) for i, b in enumerate(top) if b in rs)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, len(rs))))
        nd.append(dcg / idcg)
    print(f"{name}: NDCG@10={np.mean(nd):.5f}  nonzero={sum(1 for x in nd if x>0)}", flush=True)


# --- baseline: популярность в (microcat,region) ---
pop = h.filter(pl.col("event_time_offset_us") <= T).group_by("item_id").len().rename({"len": "pop"})
pool = cat.join(pop, on="item_id", how="left").with_columns(pl.col("pop").fill_null(0))
pool = pool.sort(["microcat_id", "region_id", "pop"], descending=[False, False, True])
pool_top = pool.group_by(["microcat_id", "region_id"], maintain_order=True).head(10)
pool_map = {}
for mc, rg, its in zip(pool_top["microcat_id"].to_list(), pool_top["region_id"].to_list(),
                       pool_top["item_id"].to_list()):
    pool_map.setdefault((mc, rg), []).append(its)

# топ-10 популярности на (mc,region) без учёта юзера
pred_pop = {}
for qi, mc, rg in zip(views["qi"].to_list(), views["a_mc"].to_list(), views["a_reg"].to_list()):
    pred_pop[qi] = pool_map.get((mc, rg), [])
eval_pred(pred_pop, "popularity(mc,region) top10 (без фильтров юзера)")
