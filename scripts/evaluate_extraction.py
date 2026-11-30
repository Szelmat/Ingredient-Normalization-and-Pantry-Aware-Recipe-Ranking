"""Prints the strict scores of every extraction system against the gold, on each label set of
extraction_eval.LABEL_SETS (see extraction_eval.evaluate_systems). Run from the project root:
python -m scripts.evaluate_extraction"""

import polars as pl

from src import extraction_eval


def main() -> None:
    scores, snapped = extraction_eval.evaluate_systems()
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3):
        print(scores.filter(pl.col("scheme") == "strict").drop("scheme"))
        print(snapped)


if __name__ == "__main__":
    main()
