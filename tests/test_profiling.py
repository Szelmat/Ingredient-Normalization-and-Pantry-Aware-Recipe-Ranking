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


def test_normalize_line_fractions_case_and_punctuation():
    lines = pl.DataFrame({"line": ["1½ cups All-Purpose flour (sifted)", "1 1⁄2 cups all purpose flour, sifted."]})
    normalized = lines.select(profiling.normalize_line(pl.col("line")))["line"].to_list()
    assert normalized == ["1 1/2 cups all purpose flour sifted"] * 2


def test_recipe_collisions_prefers_two_way_match():
    query = pl.DataFrame({"query_id": [0, 0, 0], "line": ["2 eggs", "1 cup sugar", "1 cup flour"]})
    corpus = pl.DataFrame({
        "index": [1, 1, 1, 2, 2, 2, 2, 2, 2],
        "line": ["2 eggs", "1 cup sugar", "1 cup flour sifted",
                 "2 eggs", "1 cup sugar", "1 cup flour", "1 lb beef", "2 onions", "1 can tomatoes"],
    })
    best = profiling.recipe_collisions(query, corpus).row(0, named=True)
    # Recipe 2 contains every query line exactly, but recipe 1 is the closer recipe in both directions.
    assert best["index"] == 1
    assert best["score"] > profiling.COLLISION_THRESHOLD
