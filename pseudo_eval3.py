"""Комбинации сигналов под message-цель на псевдо-валидации."""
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

qi_list = views["qi"].to_list()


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


hb = h.filter(pl.col("event_time_offset_us") <= T).select(
    ["user_id", "item_id", "event_type", "event_time_offset_us"])
hb = hb.join(cat.rename({"microcat_id": "c_mc", "region_id": "c_reg"}), on="item_id", how="left")

cand = views.select(["qi", "user_id", "anchor_item_id", "a_mc", "a_reg"]).join(
    hb.select(["user_id", "item_id", "event_type", "event_time_offset_us", "c_mc", "c_reg"]), on="user_id")
cand = cand.filter((pl.col("c_mc") == pl.col("a_mc")) & (pl.col("c_reg") == pl.col("a_reg")) &
                   (pl.col("item_id") != pl.col("anchor_item_id")))
cand = cand.join(prev.rename({"item_id": "p2"}), left_on=["user_id", "item_id"],
                 right_on=["user_id", "p2"], how="anti")

agg = cand.group_by(["qi", "item_id"]).agg(
    pl.col("event_time_offset_us").max().alias("last_t"),
    pl.col("event_type").filter(pl.col("event_type") == "view").len().alias("n_view"),
    pl.col("event_type").filter(pl.col("event_type") == "favorite").len().alias("n_fav"),
).with_columns((pl.col("last_t") - T).alias("age"))
agg = agg.with_columns(pl.Series("rec_w", np.exp(agg["age"].to_numpy() / (6 * HOUR))))

# i2i sim от якоря
a_map = views.select(["qi", "anchor_item_id"])
agg = agg.join(a_map, on="qi")
agg = agg.join(i2i.select([pl.col("item_a").alias("anchor_item_id"),
                           pl.col("item_b").alias("item_id"), "sim"]),
               on=["anchor_item_id", "item_id"], how="left")
agg = agg.with_columns(pl.col("sim").fill_null(0.0))

# популярность (просмотры до T) в паре mc+region
pop = hb.filter(pl.col("event_type") == "view").group_by(["c_mc", "c_reg", "item_id"]).len() \
    .rename({"len": "pop"})
agg = agg.join(views.select(["qi", "a_mc", "a_reg"]), on="qi")
agg = agg.join(pop.rename({"c_mc": "a_mc", "c_reg": "a_reg"}),
               on=["a_mc", "a_reg", "item_id"], how="left")
agg = agg.with_columns(pl.col("pop").fill_null(0))
pmax = agg.group_by(["qi"]).agg(pl.col("pop").max().alias("pmax"))
agg = agg.join(pmax, on="qi").with_columns((pl.col("pop") / pl.col("pmax").clip(1)).alias("pop_n"))

agg = agg.with_columns(pl.Series("fav", agg["n_fav"].to_numpy() * 1.0))
print("agg rows:", agg.height, flush=True)


def run(name, score_col):
    w = agg.with_columns(score_col.alias("s"))
    top = w.sort(["qi", "s"], descending=[False, True]).group_by("qi", maintain_order=True).head(10)
    preds = {}
    for qi, it in zip(top["qi"].to_list(), top["item_id"].to_list()):
        preds.setdefault(qi, []).append(it)
    eval_pred(preds, name)


run("rec + 3fav", pl.col("rec_w") + 3.0 * pl.col("n_fav"))
run("rec + 5fav", pl.col("rec_w") + 5.0 * pl.col("n_fav"))
run("rec + 3fav + 0.3i2i", pl.col("rec_w") + 3.0 * pl.col("n_fav") + 0.3 * pl.col("sim"))
run("rec + 3fav + 1.0i2i", pl.col("rec_w") + 3.0 * pl.col("n_fav") + 1.0 * pl.col("sim"))
run("rec + 3fav + 0.3pop", pl.col("rec_w") + 3.0 * pl.col("n_fav") + 0.3 * pl.col("pop_n"))
run("rec + 3fav + 0.3i2i + 0.3pop",
    pl.col("rec_w") + 3.0 * pl.col("n_fav") + 0.3 * pl.col("sim") + 0.3 * pl.col("pop_n"))
run("0.3i2i + 0.3pop (без recency)",
    0.3 * pl.col("sim") + 0.3 * pl.col("pop_n"))
run("rec + 3fav + 0.1i2i + 0.1pop",
    pl.col("rec_w") + 3.0 * pl.col("n_fav") + 0.1 * pl.col("sim") + 0.1 * pl.col("pop_n"))
