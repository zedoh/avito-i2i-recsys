"""Проверка answer на соответствие правилам платформы."""
import sys

import polars as pl

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"C:\Users\User\Downloads\avito"
ans_path = sys.argv[1] if len(sys.argv) > 1 else rf"{ROOT}\answer_v2.csv"
req_path = sys.argv[2] if len(sys.argv) > 2 else rf"{ROOT}\data\extracted\requests.parquet"

ans = pl.read_csv(ans_path)
reqs = pl.read_parquet(req_path)
cat = pl.read_parquet(rf"{ROOT}\data\extracted\catalog.parquet")
hist = pl.read_parquet(rf"{ROOT}\data\extracted\history.parquet",
                       columns=["user_id", "item_id", "event_type"])
print("rows:", ans.height, "requests:", reqs.height)
print("columns:", ans.columns)
print("order match:", ans["request_id"].to_list() == reqs["request_id"].to_list())

long = ans.with_columns(pl.col("item_ids").fill_null("").str.split(" ").alias("items")).explode("items") \
    .filter(pl.col("items") != "")
long = long.with_columns(pl.col("items").cast(pl.Int64))
cnt = ans["item_ids"].str.split(" ").list.len()
print("items per row: min %d max %d; empty rows: %d" % (cnt.min(), cnt.max(), (cnt == 0).sum()))
print("rows with <10:", (cnt < 10).sum())
dupe = ans["item_ids"].str.split(" ").list.n_unique() != cnt
print("rows with duplicates:", dupe.sum())

j = long.join(reqs.select(["request_id", "user_id", "anchor_item_id"]), on="request_id")
print("anchor in answer:", j.filter(pl.col("items") == pl.col("anchor_item_id")).height)

jm = j.join(cat.rename({"microcat_id": "c_mc", "region_id": "c_reg"}),
            left_on="items", right_on="item_id", how="left")
reqs2 = reqs.join(cat.rename({"microcat_id": "a_mc", "region_id": "a_reg"}),
                  left_on="anchor_item_id", right_on="item_id", how="left")
jm = jm.join(reqs2.select(["request_id", "a_mc", "a_reg"]), on="request_id")
badmeta = jm.filter((pl.col("c_mc") != pl.col("a_mc")) | (pl.col("c_reg") != pl.col("a_reg")))
print("wrong microcat/region:", badmeta.height)

mess = hist.filter(pl.col("event_type") == "first_text_message") \
    .select(["user_id", "item_id"]).unique()
badm = j.join(mess, left_on=["user_id", "items"], right_on=["user_id", "item_id"], how="inner")
print("ever-messaged items in answer:", badm.height)
print("requests with violations:", badm["request_id"].n_unique())
