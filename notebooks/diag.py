import polars as pl
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from src import data as d
from src.config import OUT_DIR, VAL_DAYS, DAY, US

hist = d.load_history()
tmax = int(hist["event_time_offset_us"].max())
t_start = tmax - VAL_DAYS * DAY
val = hist.filter(
    (pl.col("event_type_id") == 0)
    & (pl.col("event_time_offset_us") >= t_start)
).select(["user_id", "item_id", "event_time_offset_us"])
val = val.sample(n=150000, seed=42)

i2i = pl.read_parquet(OUT_DIR / "i2i_train.parquet")
items_with_nb = set(i2i["item_a"].unique().to_list())
anchors = set(val["item_id"].unique().to_list())
print("val anchors:", len(anchors), "with train neighbors:", len(anchors & items_with_nb))
print("fraction:", len(anchors & items_with_nb) / len(anchors))

cat = pl.read_parquet(OUT_DIR / "cat_pop_train.parquet")
print("cat_pop rows:", cat.height, "microcats:", cat["microcat_id"].n_unique())
print(cat.head(3))
print("max cat score:", cat["score"].max())

# sample: one anchor that IS in train i2i
a = list(anchors & items_with_nb)[0]
print("anchor", a, "neighbors:")
print(i2i.filter(pl.col("item_a") == a).sort("sim", descending=True).head(5))
print("anchor events in train:", hist.filter((pl.col("item_id") == a) & (pl.col("event_time_offset_us") < t_start)).height)
print("anchor events total:", hist.filter(pl.col("item_id") == a).height)
