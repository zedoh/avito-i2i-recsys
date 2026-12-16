"""Загрузка и подготовка данных."""
import polars as pl
from src.config import DATA_DIR, OUT_DIR


def load_catalog() -> pl.DataFrame:
    cat = pl.read_parquet(DATA_DIR / "catalog.parquet")
    return cat


def load_history() -> pl.DataFrame:
    """Только нужные колонки, сортировка по юзеру и времени."""
    df = pl.read_parquet(DATA_DIR / "history.parquet", columns=[
        "user_id", "item_id", "event_type", "event_time_offset_us",
        "microcat_id", "location_id", "region_id",
    ])
    df = df.with_columns(
        pl.col("event_type").replace_strict(
            {"view": 0, "favorite": 1, "first_text_message": 2},
            return_dtype=pl.Int8,
        ).alias("event_type_id"),
    )
    df = df.with_columns(
        pl.col("event_type_id").replace({0: 1.0, 1: 5.0, 2: 10.0}).alias("w"),
    )
    df = df.sort(["user_id", "event_time_offset_us"])
    return df


def load_requests(extra: bool = False) -> pl.DataFrame:
    name = "requests_extra.parquet" if extra else "requests.parquet"
    return pl.read_parquet(DATA_DIR / name)


def build_item_meta(hist: pl.DataFrame, cat: pl.DataFrame) -> pl.DataFrame:
    """Мета айтема: микрокатегория/локация/регион.

    Каталог — источник истины; для айтемов из истории, которых нет в каталоге,
    берём мету из событий. NULL-регион дозаполняем из истории.
    """
    hist_meta = (
        hist.group_by("item_id")
        .agg(pl.col("microcat_id").mode().first().alias("h_microcat"),
             pl.col("location_id").mode().first().alias("h_location"),
             pl.col("region_id").drop_nulls().mode().first().alias("h_region"))
    )
    meta = cat.join(hist_meta, on="item_id", how="full", coalesce=True)
    meta = meta.with_columns(
        pl.col("microcat_id").fill_null(pl.col("h_microcat")),
        pl.col("location_id").fill_null(pl.col("h_location")),
        pl.col("region_id").fill_null(pl.col("h_region")),
    )
    meta = meta.select(["item_id", "microcat_id", "location_id", "region_id"])
    return meta
