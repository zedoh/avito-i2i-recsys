"""Проверка дополнительных признаков скоринга на псевдо-валидации."""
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
views = views.join(cat.rename({"microcat_id": "a_mc", "region_id": "a_reg",
                               "location_id": "a_loc"}),
                   left_on="anchor_item_id", right_on="item_id", how="left")

msgs = h.filter((pl.col("event_type") == "first_text_message") &
                (pl.col("event_time_offset_us") > T) &
                (pl.col("event_time_offset_us") <= T + 24 * HOUR))
msgs = msgs.join(cat.rename({"microcat_id": "m_mc", "region_id": "m_reg"}), on="item_id", how="left")
rel = {}
jj = views.select(["qi", "user_id", "anchor_item_id", "a_mc", "a_reg"]).join(
    msgs.select(["user_id", "item_id", "m_mc", "m_reg"]), on="user_id")
jj = jj.filter((pl.col("m_mc") == pl.col("a_mc")) & (pl.col("m_reg") == pl.col("a_reg")) &
               (pl.col("item_id") != pl.col("anchor_item_id")))
prev = h.filter((pl.col("event_type") == "first_text_message") &
                (pl.col("event_time_offset_us") <= T)).select(["user_id", "item_id"]).unique()
jj = jj.join(prev.rename({"item_id": "pit"}), left_on=["user_id", "item_id"],
             right_on=["user_id", "pit"], how="anti")
for qi, it in zip(jj["qi"].to_list(), jj["item_id"].to_list()):
    rel.setdefault(qi, set()).add(it)
qi_list = views["qi"].to_list()
print("queries with R_q:", len(rel), flush=True)


def eval_pred(preds, name):
    nd = []
    for qi in qi_list:
        top = preds.get(qi, [])[:10]
        rs = rel.get(qi)
        if not rs:
            nd.append(0.0)
            continue
        dcg = sum(1.0 / math.log2(i + 2) for i, b in enumerate(top) if b in rs)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, len(rs))))
        nd.append(dcg / idcg)
    print(f"{name}: NDCG@10={np.mean(nd):.5f}  nonzero={sum(1 for x in nd if x>0)}", flush=True)


# --- пул: события юзера в той же mc+region ---
hb = h.filter(pl.col("event_time_offset_us") <= T).select(
    ["user_id", "item_id", "event_type", "event_time_offset_us"])
hb = hb.join(cat.rename({"microcat_id": "c_mc", "region_id": "c_reg",
                         "location_id": "c_loc"}), on="item_id", how="left")

cand = views.select(["qi", "user_id", "anchor_item_id", "a_mc", "a_reg", "a_loc"]).join(
    hb.select(["user_id", "item_id", "event_type", "event_time_offset_us",
               "c_mc", "c_reg", "c_loc"]), on="user_id")
cand = cand.filter((pl.col("c_mc") == pl.col("a_mc")) & (pl.col("c_reg") == pl.col("a_reg")) &
                   (pl.col("item_id") != pl.col("anchor_item_id")))
cand = cand.join(prev.rename({"item_id": "p2"}), left_on=["user_id", "item_id"],
                 right_on=["user_id", "p2"], how="anti")
print("cand rows:", cand.height, flush=True)

# агрегаты по (qi, item)
agg = cand.group_by(["qi", "item_id"]).agg(
    pl.col("event_time_offset_us").max().alias("last_t"),
    pl.col("event_type").filter(pl.col("event_type") == "view").len().alias("n_view"),
    pl.col("event_type").filter(pl.col("event_type") == "favorite").len().alias("n_fav"),
    pl.col("c_loc").first().alias("c_loc"),
)
agg = agg.join(views.select(["qi", "a_loc"]), on="qi")
agg = agg.with_columns((pl.col("c_loc") == pl.col("a_loc")).alias("same_loc"))

last_np = agg["last_t"].to_numpy()
# recency sum: по событиям нельзя из agg -> отдельно
ru = cand.group_by(["qi", "item_id"]).agg(
    pl.col("event_time_offset_us").map_batches(
        lambda s: np.exp((s.to_numpy() - T) / (6 * HOUR)).sum(),
        return_dtype=pl.Float64, returns_scalar=True).alias("rec_sum"))
agg = agg.join(ru, on=["qi", "item_id"])

# i2i sim
a_map = views.select(["qi", "anchor_item_id"])
agg = agg.join(a_map, on="qi")
agg = agg.join(i2i.select([pl.col("item_a").alias("anchor_item_id"),
                           pl.col("item_b").alias("item_id"), "sim"]),
               on=["anchor_item_id", "item_id"], how="left")
agg = agg.with_columns(pl.col("sim").fill_null(0.0))
agg = agg.with_columns((pl.col("sim") / pl.col("sim").max().over("qi")).alias("sim_n"))
agg = agg.with_columns(pl.Series("rec_last", np.exp((last_np - T) / (6 * HOUR))))
print("agg rows:", agg.height, flush=True)


def run(name, expr):
    w = agg.with_columns(expr.alias("s"))
    top = w.sort(["qi", "s"], descending=[False, True]).group_by("qi", maintain_order=True).head(10)
    preds = {}
    for qi, it in zip(top["qi"].to_list(), top["item_id"].to_list()):
        preds.setdefault(qi, []).append(it)
    eval_pred(preds, name)


base = pl.col("rec_last") + 3.0 * pl.col("n_fav") + 0.05 * pl.col("sim_n")
run("current (rec_last+3fav+0.05sim)", base)
run("+ n_view*0.05", base + 0.05 * pl.col("n_view"))
run("+ n_view*0.1", base + 0.1 * pl.col("n_view"))
run("+ same_loc*0.05", base + 0.05 * pl.col("same_loc").cast(pl.Float64))
run("+ same_loc*0.1", base + 0.1 * pl.col("same_loc").cast(pl.Float64))
run("rec_sum instead rec_last", pl.col("rec_sum") + 3.0 * pl.col("n_fav") + 0.05 * pl.col("sim_n"))
run("rec_sum + n_view*0.05", pl.col("rec_sum") + 3.0 * pl.col("n_fav") + 0.05 * pl.col("sim_n") + 0.05 * pl.col("n_view"))
run("rec_sum + same_loc*0.05", pl.col("rec_sum") + 3.0 * pl.col("n_fav") + 0.05 * pl.col("sim_n") + 0.05 * pl.col("same_loc").cast(pl.Float64))
run("fav*5", pl.col("rec_last") + 5.0 * pl.col("n_fav") + 0.05 * pl.col("sim_n"))
run("fav*8", pl.col("rec_last") + 8.0 * pl.col("n_fav") + 0.05 * pl.col("sim_n"))
run("fav*1", pl.col("rec_last") + 1.0 * pl.col("n_fav") + 0.05 * pl.col("sim_n"))
