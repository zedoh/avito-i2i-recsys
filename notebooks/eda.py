import polars as pl
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA = Path("data/extracted")

for name in ["catalog", "history", "requests", "requests_extra"]:
    f = DATA / f"{name}.parquet"
    df = pl.read_parquet(f)
    print(f"\n===== {name} =====")
    print("shape:", df.shape)
    print("schema:", df.schema)
    print(df.head(3))
    if name == "catalog":
        print("nulls:", df.null_count().to_dict(as_series=False))
        print("n unique item_id:", df["item_id"].n_unique(), " microcat:", df["microcat_id"].n_unique(),
              " location:", df["location_id"].n_unique(), " region:", df["region_id"].n_unique())
    if name == "history":
        print("event_type counts:")
        print(df.group_by("event_type").len())
        print("nulls:", df.null_count().to_dict(as_series=False))
        print("n unique user:", df["user_id"].n_unique(), " item:", df["item_id"].n_unique(),
              " microcat:", df["microcat_id"].n_unique())
        print("time min/max (us):", df["event_time_offset_us"].min(), df["event_time_offset_us"].max())
        print("time span days:", (df["event_time_offset_us"].max() - df["event_time_offset_us"].min()) / 86_400_000_000)
        print("items in catalog:", pl.read_parquet(DATA / "catalog.parquet")["item_id"].n_unique())
        print("history items not in catalog:",
              df.select("item_id").unique().join(pl.read_parquet(DATA / "catalog.parquet").select("item_id"), on="item_id", how="anti").height)
    if name.startswith("requests"):
        print("n unique user:", df["user_id"].n_unique(), " anchor:", df["anchor_item_id"].n_unique())
        print("time min/max (us):", df["anchor_view_offset_us"].min(), df["anchor_view_offset_us"].max())
