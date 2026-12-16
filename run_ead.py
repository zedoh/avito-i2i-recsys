import polars as pl
from pathlib import Path


def inspect_data(data_dir: str = "data/raw"):
    for file in Path(data_dir).glob("*"):
        print(f"\n{'=' * 40}\nFILE: {file.name}\n{'=' * 40}")
        if file.suffix == ".parquet":
            df = pl.read_parquet(file)
        elif file.suffix == ".csv":
            df = pl.read_csv(file)
        else:
            continue

        print(f"Shape: {df.shape}")
        print("\nSchema & Nulls:")
        for col, dtype in df.schema.items():
            nulls = df[col].null_count()
            print(f"  - {col}: {dtype} (nulls: {nulls})")
        print("\nFirst 5 rows:")
        print(df.head(5))


if __name__ == "__main__":
    inspect_data()