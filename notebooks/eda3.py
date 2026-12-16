import polars as pl
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA = Path("data/extracted")
US = 1_000_000
hist = pl.read_parquet(DATA / "history.parquet", columns=["user_id", "item_id", "event_time_offset_us"])
hist = hist.sort(["user_id", "event_time_offset_us"]).with_columns(
    (pl.col("event_time_offset_us").diff().over("user_id") > 30 * 60 * US).fill_null(True).alias("new_sess")
).with_columns(pl.col("new_sess").cum_sum().over("user_id").alias("sess_id"))

sess = hist.group_by(["user_id", "sess_id"]).len()
for cap in [15, 20, 30, 50]:
    n = pl.col("len").clip(upper_bound=cap)
    pairs = sess.select(((n * (n - 1) / 2).sum()).alias("pairs")).item()
    print(f"cap={cap}: pairs={pairs/1e6:.0f}M")

# same but with dedupe of consecutive repeats
hist2 = hist.with_columns(
    (pl.col("item_id") != pl.col("item_id").shift(1).over("user_id")).alias("new_item"))
hist2 = hist2.filter(pl.col("new_item"))
sess2 = hist2.group_by(["user_id", "sess_id"]).len()
for cap in [15, 20, 30]:
    n = pl.col("len").clip(upper_bound=cap)
    pairs = sess2.select(((n * (n - 1) / 2).sum()).alias("pairs")).item()
    print(f"dedupe, cap={cap}: pairs={pairs/1e6:.0f}M")

# distribution of session sizes at cap 30
s = sess.select(pl.col("len").clip(upper_bound=30).alias("n"))
print(s.group_by("n").len().sort("n", descending=True).head(10))
