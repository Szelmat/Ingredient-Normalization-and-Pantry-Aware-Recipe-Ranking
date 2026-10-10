"""raw -> interim. Run once from the project root: python -m scripts.clean"""

from src import cleaning, io

RAW_PATH = io.RAW_DIR / "recipenlg_v1.csv"
CLEAN_PATH = io.INTERIM_DIR / "recipes_clean_v1.parquet"


def main() -> None:
    raw = io.read_frame(RAW_PATH)
    clean = cleaning.clean_corpus(raw)
    assert clean.height == raw.height, "Cleaning must not drop rows"
    io.write_frame(clean, CLEAN_PATH)
    print(f"Wrote {clean.height} rows to {CLEAN_PATH.relative_to(io.ROOT_DIR)}")


if __name__ == "__main__":
    main()
