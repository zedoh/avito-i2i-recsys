"""Диагностика: какие сигналы предсказывают first_text_message в окне после отсечения."""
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
i2i = pl.read_parquet(rf"{ROOT}\data\processed\i2i_final.parquet")
print("loaded", flush=True)

views = h.filter((pl.col("event_type") == "view") &
                 (pl.col("event_time_offset_us") <= T) &
                 (pl.col("event_time_offset_us") > T - 6 * HOUR))
views = views.select(["user_id", "item_id", "event_time_offset_us"]).sample(
    n=min(NPSEUDO, views.height), seed=42)
views = views.rename({"item_id": "anchor_item_id", "event_time_offset_us": "anchor_t"})
views = views.with_row_index("qi")
views = views.join(cat.rename({"microcat_id": "a_mc", "region_id": "a_reg"}),
                   left_on="anchor_item_id", right_on="item_id", how="left")

msgs = h.filter((pl.col("event_type") == "first_text_message") &
                (pl.col("event_time_offset_us") > T) &
                (pl.col("event_time_offset_us") <= T + 24 * HOUR))
msgs = msgs.join(cat.rename({"microcat_id": "m_mc", "region_id": "m_reg"}), on="item_id", how="left")
j = views.select(["qi", "user_id", "anchor_item_id", "a_mc", "a_reg"]).join(
    msgs.select(["user_id", "item_id", "m_mc", "m_reg"]), on="user_id")
j = j.filter((pl.col("m_mc") == pl.col("a_mc")) & (pl.col("m_reg") == pl.col("a_reg")) &
             (pl.col("item_id") != pl.col("anchor_item_id")))
prev = h.filter((pl.col("event_type") == "first_text_message") &
                (pl.col("event_time_offset_us") <= T)).select(["user_id", "item_id"]).unique()
j = j.join(prev.rename({"item_id": "pit"}), left_on=["user_id", "item_id"],
           right_on=["user_id", "pit"], how="anti")
rel = {}
for qi, it in zip(j["qi"].to_list(), j["item_id"].to_list()):
    rel.setdefault(qi, set()).add(it)
print("queries with R_q:", len(rel), flush=True)

# --- диагностика: был ли rel-айтем в истории юзера до T ---
hist_before = h.filter(pl.col("event_time_offset_us") <= T).select(["user_id", "item_id", "event_type", "event_time_offset_us"])
hp = hist_before.group_by(["user_id", "item_id"]).agg(pl.col("event_type").unique().alias("types"))
jj = j.join(hp, on=["user_id", "item_id"], how="left")
print("rel items total:", jj.height)
print("  viewed before T:", jj.filter(pl.col("types").list.contains("view")).height)
print("  favorite before T:", jj.filter(pl.col("types").list.contains("favorite")).height)
print("  seen before T (any):", jj.filter(pl.col("types").is_not_null()).height)
print("  NOT seen before T:", jj.filter(pl.col("types").is_null()).height)


def eval_pred(preds, name):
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


def clean(predlist, qi):
    """Убрать якорь и ранее написанное (грубый вариант: только anchor)."""
    return [x for x in predlist if x != views["anchor_item_id"][qi]][:10]


# --- baseline B: недавно просмотренные юзером (в той же mc+region) ---
# позиция в выборке: для каждого qi — все view-события юзера до T в той же mc+region
uv = hist_before.filter(pl.col("event_type") == "view").join(
    cat.rename({"microcat_id": "v_mc", "region_id": "v_reg"}), on="item_id", how="left")
uv = uv.select(["user_id", "item_id", "event_time_offset_us", "v_mc", "v_reg"]).unique()
jj2 = views.select(["qi", "user_id", "anchor_item_id", "a_mc", "a_reg"]).join(uv, on="user_id")
jj2 = jj2.filter((pl.col("v_mc") == pl.col("a_mc")) & (pl.col("v_reg") == pl.col("a_reg")) &
                 (pl.col("item_id") != pl.col("anchor_item_id")))
jj2 = jj2.join(prev.rename({"item_id": "pit2"}), left_on=["user_id", "item_id"],
               right_on=["user_id", "pit2"], how="anti")
jj2 = jj2.sort(["qi", "event_time_offset_us"], descending=[False, True])
recent = {}
for qi, it in zip(jj2["qi"].to_list(), jj2["item_id"].to_list()):
    lst = recent.setdefault(qi, [])
    if it not in lst:
        lst.append(it)
print("queries with recent-view candidates:", len(recent), flush=True)
eval_pred(recent, "recently viewed items (same mc+reg)")

# --- baseline C: i2i соседи якоря среди допустимых ---
nb = i2i.rename({"item_a": "anchor_item_id", "item_b": "item_id"}).select(
    ["anchor_item_id", "item_id", "sim"])
nbj = views.select(["qi", "anchor_item_id", "a_mc", "a_reg"]).join(nb, on="anchor_item_id")
nbj = nbj.join(cat.rename({"microcat_id": "c_mc", "region_id": "c_reg"}), on="item_id", how="left")
nbj = nbj.filter((pl.col("c_mc") == pl.col("a_mc")) & (pl.col("c_reg") == pl.col("a_reg")))
nbj = nbj.sort(["qi", "sim"], descending=[False, True])
i2ip = {}
for qi, it in zip(nbj["qi"].to_list(), nbj["item_id"].to_list()):
    i2ip.setdefault(qi, []).append(it)
print("queries with i2i candidates:", len(i2ip), flush=True)
eval_pred(i2ip, "i2i neighbors (allowed mc+reg)")

# --- D: объединить: i2i, затем recent ---
comb = {}
for qi in views["qi"].to_list():
    lst = list(i2ip.get(qi, []))[:10]
    for it in recent.get(qi, []):
        if it not in lst:
            lst.append(it)
    comb[qi] = lst[:10]
eval_pred(comb, "i2i + recent blend")
