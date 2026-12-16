"""Точечный дебаг rank_requests_v2 на маленьком валидационном сете."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import polars as pl
from src import data as d
from src.config import OUT_DIR, VAL_DAYS, DAY, US
from src.ranking import Model, build_user_features, rank_requests_v2
from src.validate import make_validation_set, compute_labels, compute_next_labels, evaluate
from main import load_seen_pairs

hist = d.load_history()
tmax = int(hist["event_time_offset_us"].max())
val = make_validation_set(hist, tmax).head(3000)
labels = compute_labels(hist, val, tmax)
next_labels = compute_next_labels(hist, val, tmax)
print("val rows:", val.height, "with labels:", sum(1 for v in labels.values() if v))

i2i = pl.read_parquet(OUT_DIR / "i2i_train.parquet")
print("i2i rows:", i2i.height)
cat = pl.read_parquet(OUT_DIR / "cat_pop_train.parquet")
print("cat_pop rows:", cat.height)

anchors = set(val["anchor_item_id"].to_list())
nb_items = set(i2i["item_a"].unique().to_list())
print("anchors with neighbors:", len(anchors & nb_items), "/", len(anchors))

model = Model("train")
user_feats = build_user_features(hist, val)
seen_pairs = load_seen_pairs(hist, set(val["user_id"].to_list()))
print("user_feats requests:", len(user_feats), "seen_pairs rows:", seen_pairs.height)

preds = rank_requests_v2(model, val, user_feats, "train", seen_pairs,
                         w_anchor=1.0, w_user=0.4, w_cat=0.15)
print("preds requests:", len(preds))
m = evaluate(preds, labels, next_labels)
print(m)

# покажем первые 3 запроса: предикт и лейблы
rows = val.head(3)
for r in rows.iter_rows(named=True):
    rid = r["request_id"]
    a = r["anchor_item_id"]
    print(f"\n{rid} user={r['user_id']} anchor={a} mc={model.microcat_of(a)}")
    print("  anchor neighbors:", len(model.neighbors(a)[0]))
    print("  pred:", preds.get(rid))
    print("  labels:", list(labels.get(rid, {}).items())[:10])
    print("  next:", next_labels.get(rid))
