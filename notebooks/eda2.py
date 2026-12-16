import polars as pl
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA = Path("data/extracted")
hist = pl.read_parquet(DATA / "history.parquet")
catalog = pl.read_parquet(DATA / "catalog.parquet")
req = pl.read_parquet(DATA / "requests.parquet")
reqx = pl.read_parquet(DATA / "requests_extra.parquet")

US = 1_000_000

# --- user stats ---
print("events per user quantiles:")
print(hist.group_by("user_id").len()["len"].describe())
print("\ndistinct items per user quantiles:")
print(hist.select("user_id", "item_id").unique().group_by("user_id").len()["len"].describe())

# sum of squared distinct item counts (pair explosion estimate)
ui = hist.select("user_id", "item_id").unique()
print("\nsum k^2 over users (full co-occurrence pair estimate):",
      ui.group_by("user_id").agg((pl.col("item_id").count() ** 2).alias("k2"))
      .select(pl.col("k2").sum()).item())

# --- session stats: gap > 30 min starts new session ---
h = hist.sort(["user_id", "event_time_offset_us"]).with_columns(
    (pl.col("event_time_offset_us").diff().over("user_id") > 30 * 60 * US).fill_null(True).alias("new_sess"),
    (pl.col("item_id") != pl.col("item_id").shift(1).over("user_id")).alias("new_item"),
)
h = h.with_columns(pl.col("new_sess").cum_sum().over("user_id").alias("sess_id"))
print("\nsession length quantiles (events per session):")
print(h.group_by(["user_id", "sess_id"]).len()["len"].describe())
print("\nsessions > 30 events:", h.group_by(["user_id", "sess_id"]).len().filter(pl.col("len") > 30).height)

# pair estimate within sessions (sum n^2/2)
sess = h.group_by(["user_id", "sess_id"]).len()
print("sum n(n-1)/2 over sessions:", sess.select(
    ((pl.col("len").clip(upper_bound=50)) * ((pl.col("len").clip(upper_bound=50)) - 1) / 2).sum()).item())

# --- time-based dedupe check: how much repeats ---
print("\nconsecutive same-item repeat fraction:", h.filter(~pl.col("new_item")).height / h.height)

# --- anchor coverage ---
print("\nrequests anchors in history:", req.select("anchor_item_id").unique().join(hist.select("item_id").unique(), left_on="anchor_item_id", right_on="item_id").height,
      "of", req["anchor_item_id"].n_unique())
print("requests anchors in catalog:", req.select("anchor_item_id").unique().join(catalog.select("item_id"), left_on="anchor_item_id", right_on="item_id").height)
print("request users with any history:", req.select("user_id").unique().join(hist.select("user_id").unique(), on="user_id").height,
      "of", req["user_id"].n_unique())

# --- labels: user events strictly after anchor time, up to +6h ---
# limit to view/fav/msg of the same user after t
ev = hist.select(["user_id", "item_id", "event_type", "event_time_offset_us"])
joined = req.select(["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"]).join(
    ev, on="user_id"
).filter(
    (pl.col("event_time_offset_us") > pl.col("anchor_view_offset_us"))
    & (pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us") + 6 * 3600 * US)
)
print("\nrequests with >=1 future event in 6h:",
      joined.select("request_id").unique().height, "of", req.height)
lab = joined.group_by("request_id").len().sort("len")
print("future events per request quantiles:")
print(lab["len"].describe())
# weighted labels: view=1 fav=5 msg=10
w = joined.with_columns(pl.when(pl.col("event_type") == "first_text_message").then(10)
                        .when(pl.col("event_type") == "favorite").then(5)
                        .otherwise(1).alias("w"))
print("requests with future non-view (fav/msg) event in 6h:",
      w.filter(pl.col("event_type") != "view").select("request_id").unique().height)
print("weighted sum of future events per request, mean:",
      w.group_by("request_id").agg(pl.col("w").sum())["w"].mean())

# --- item popularity ---
ip = hist.group_by("item_id").agg(
    pl.col("event_type").eq("view").sum().alias("views"),
    pl.col("event_type").eq("favorite").sum().alias("favs"),
    pl.col("event_type").eq("first_text_message").sum().alias("msgs"),
)
print("\nitem popularity quantiles:")
print(ip["views"].describe())
print("items with >=5 views:", ip.filter(pl.col("views") >= 5).height)
print("items with >=2 views:", ip.filter(pl.col("views") >= 2).height)

# microcat distribution
print("\nviews per microcat:")
print(hist.filter(pl.col("event_type") == "view").group_by("microcat_id").len().sort("len", descending=True))

# how many history events in last 6h / last 2 days
tmax = hist["event_time_offset_us"].max()
print("\ntmax:", tmax)
print("events in last 6h:", hist.filter(pl.col("event_time_offset_us") >= tmax - 6 * 3600 * US).height)
print("events in last 2d:", hist.filter(pl.col("event_time_offset_us") >= tmax - 2 * 86400 * US).height)
print("views in last 2d:", hist.filter((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") >= tmax - 2 * 86400 * US)).height)

# anchor time distribution vs request time: anchors are views of user? check anchor event exists at that exact time
print("\nanchor view events present in history at anchor time:")
a = req.join(hist, left_on=["user_id", "anchor_item_id", "anchor_view_offset_us"],
             right_on=["user_id", "item_id", "event_time_offset_us"])
print(a.height, "of", req.height)
a2 = reqx.join(hist, left_on=["user_id", "anchor_item_id", "anchor_view_offset_us"],
               right_on=["user_id", "item_id", "event_time_offset_us"])
print("extra:", a2.height, "of", reqx.height)
