import polars as pl

h = pl.read_parquet(r"C:\Users\User\Downloads\avito\data\extracted\history.parquet",
                    columns=["user_id", "item_id", "event_type", "event_time_offset_us"])
m = h.filter(pl.col("event_type") == "first_text_message")
print("all first_text_message:", m.height)
for cut in [-21600000000, -86400000000, -172800000000]:
    mm = m.filter(pl.col("event_time_offset_us") > cut)
    print("messages after", cut, ":", mm.height, "users:", mm["user_id"].n_unique())

req = pl.read_parquet(r"C:\Users\User\Downloads\avito\data\extracted\requests.parquet")
print("request users:", req["user_id"].n_unique(), "requests:", req.height)
mm = m.filter(pl.col("event_time_offset_us") > -21600000000)
overlap = set(mm["user_id"].to_list()) & set(req["user_id"].to_list())
print("message users in requests:", mm["user_id"].n_unique(), "overlap:", len(overlap))
j = req.join(mm.select(["user_id", "item_id"]).rename({"item_id": "anchor_item_id"}),
             on=["user_id", "anchor_item_id"])
print("requests whose anchor is a message item:", j.height)

# distribution of messages within (-6h, 0]
print("msgs (-6h,0] time stats:", mm["event_time_offset_us"].min(), mm["event_time_offset_us"].max())
print("msgs per user in window:", mm.group_by("user_id").len()["len"].describe())
# do users in requests have messages after cutoff at all?
print("overlap users with >=1 msg:", len(overlap))
