"""Единый пул кандидатов + веса сигналов под message-цель (псевдо-валидация)."""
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


# ---------- пул A: просмотренное/фавориченное юзером (как раньше) ----------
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
    pl.col("event_type").filter(pl.col("event_type") == "favorite").len().alias("n_fav"),
    pl.col("event_type").filter(pl.col("event_type") == "view").len().alias("n_view"),
    pl.col("event_time_offset_us").map_batches(
        lambda s: np.exp((s.to_numpy() - T) / (6 * HOUR)).sum(),
        return_dtype=pl.Float64, returns_scalar=True).alias("rec_sum"),
).with_columns((pl.col("last_t") - T).alias("age"))
agg = agg.with_columns(pl.Series("rec_w", np.exp(agg["age"].to_numpy() / (6 * HOUR))))
agg = agg.select(["qi", "item_id", "rec_w", "n_fav", "n_view", "rec_sum"])
print("pool A:", agg.height, flush=True)

# ---------- пул B: i2i-соседи якоря (допустимые) ----------
nb = i2i.select([pl.col("item_a").alias("anchor_item_id"), pl.col("item_b").alias("item_id"),
                 pl.col("sim")])
b = views.select(["qi", "user_id", "anchor_item_id", "a_mc", "a_reg"]).join(nb, on="anchor_item_id")
b = b.join(cat.rename({"microcat_id": "x_mc", "region_id": "x_reg"}), on="item_id", how="left")
b = b.filter((pl.col("x_mc") == pl.col("a_mc")) & (pl.col("x_reg") == pl.col("a_reg")) &
             (pl.col("item_id") != pl.col("anchor_item_id")))
b = b.join(prev.rename({"item_id": "p3"}), left_on=["user_id", "item_id"],
           right_on=["user_id", "p3"], how="anti")
b = b.select(["qi", "item_id", "sim"])
# sim нормализуем на макс по запросу
b = b.with_columns((pl.col("sim") / pl.col("sim").max().over("qi")).alias("sim_n"))
print("pool B:", b.height, flush=True)

# ---------- пул C: популярные в (mc, region) ----------
pop = hb.filter(pl.col("event_type") == "view").group_by(["c_mc", "c_reg", "item_id"]).len().rename({"len": "pop"})
pop = pop.sort(["c_mc", "c_reg", "pop"], descending=[False, False, True])
popn = pop.group_by(["c_mc", "c_reg"], maintain_order=True).head(50).rename({"c_mc": "a_mc", "c_reg": "a_reg"})
c = views.select(["qi", "user_id", "a_mc", "a_reg"]).join(popn, on=["a_mc", "a_reg"])
c = c.join(views.select(["qi", "anchor_item_id"]), on="qi").filter(pl.col("item_id") != pl.col("anchor_item_id"))
c = c.join(prev.rename({"item_id": "p4"}), left_on=["user_id", "item_id"],
           right_on=["user_id", "p4"], how="anti")
c = c.select(["qi", "item_id", "pop"])
c = c.with_columns((pl.col("pop") / pl.col("pop").max().over("qi")).alias("pop_n"))
print("pool C:", c.height, flush=True)

# ---------- объединяем пулы ----------
allc = agg.join(b, on=["qi", "item_id"], how="full", coalesce=True) \
          .join(c, on=["qi", "item_id"], how="full", coalesce=True)
allc = allc.with_columns([pl.col(c).fill_null(0) for c in
                          ["rec_w", "n_fav", "sim_n", "pop_n", "n_view", "rec_sum"]])
print("combined candidates:", allc.height, flush=True)

# --- конверсия айтема: сообщения/просмотры (до T) ---
im = hb.filter(pl.col("event_type") == "first_text_message").group_by("item_id") \
    .len().rename({"len": "n_msg"})
iv = hb.filter(pl.col("event_type") == "view").group_by("item_id") \
    .len().rename({"len": "n_vw_all"})
conv = im.join(iv, on="item_id", how="full", coalesce=True).fill_null(0)
conv = conv.with_columns((pl.col("n_msg") / (pl.col("n_vw_all") + 10)).alias("conv"))
allc = allc.join(conv.select(["item_id", "conv", "n_msg"]), on="item_id", how="left")
allc = allc.with_columns(pl.col("conv").fill_null(0), pl.col("n_msg").fill_null(0))


def run(name, expr):
    w = allc.with_columns(expr.alias("s"))
    top = w.sort(["qi", "s"], descending=[False, True]).group_by("qi", maintain_order=True).head(10)
    preds = {}
    for qi, it in zip(top["qi"].to_list(), top["item_id"].to_list()):
        preds.setdefault(qi, []).append(it)
    eval_pred(preds, name)


base = pl.col("rec_sum") + 3.0 * pl.col("n_fav") + 0.05 * pl.col("sim_n")
run("base rec_sum+3fav+0.05sim", base)
for w in [0.05, 0.1, 0.2, 0.5, 1.0]:
    run(f"base + {w}conv", base + w * pl.col("conv"))
run("base + 0.1log(nmsg+1)", base + 0.1 * pl.col("n_msg").log1p())
run("base + 0.05conv + 0.1sim", base + 0.05 * pl.col("conv") + 0.1 * pl.col("sim_n"))
run("conv only + 0.05sim", 0.2 * pl.col("conv") + 0.05 * pl.col("sim_n"))
