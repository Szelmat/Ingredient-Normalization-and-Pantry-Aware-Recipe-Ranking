import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import profiling


def test_add_domain_merges_www_and_case():
    df = pl.DataFrame({"link": ["www.Food.com/recipe/1", "https://food.com/x", " allrecipes.com/r?id=2"]})
    assert profiling.add_domain(df)["domain"].to_list() == ["food.com", "food.com", "allrecipes.com"]


def test_share_table_weighted_and_unweighted_rows():
    lines = pl.DataFrame({"domain": ["a", "a", "a", "b"], "line": ["1 cup", "1 cup", "salt", "salt"]})
    table = profiling.share_table(lines, {"cup": pl.col("line").str.contains("cup")})
    assert table["cup"].to_list() == [50.0, 33.4, 66.7, 0.0]
