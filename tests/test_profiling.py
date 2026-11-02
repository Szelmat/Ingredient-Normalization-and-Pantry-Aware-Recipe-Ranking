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


def test_tasteset_copies_keeps_only_matches_above_the_threshold():
    tasteset = pl.DataFrame({"ingredients": ["2 eggs\n1 cup sugar\n1 cup flour", "1 lb beef\n2 onions"]})
    df = pl.DataFrame({
        "index": [0, 1, 2],
        "ingredients": [
            "2 eggs\n1 cup sugar\n1 cup flour\n",
            "2 eggs\n1 cup sugar\n1 cup flour\n",
            "2 eggs\n1 lb beef\n3 carrots\n1 can tomatoes\n",
        ],
    })
    candidates = profiling.tasteset_candidates(df, tasteset)
    copies = profiling.tasteset_copies(df, candidates)
    assert copies["index"].to_list() == [0, 1]
    assert copies["query_id"].unique().to_list() == [0]


def test_tasteset_copies_without_overlap_is_empty():
    tasteset = pl.DataFrame({"ingredients": ["1 lb beef\n2 onions"]})
    df = pl.DataFrame({"index": [0], "ingredients": ["2 eggs\n"]})
    assert profiling.tasteset_copies(df, profiling.tasteset_candidates(df, tasteset)).is_empty()


def test_best_tasteset_matches_scores_every_sharing_tasteset_recipe():
    # 12 TASTEset recipes share "2 eggs" with the sample, more than the default 10 candidates; the copy is the last.
    tasteset = pl.DataFrame({"ingredients": [f"2 eggs\n{i} cups water" for i in range(11)] + ["2 eggs\n1 cup sugar"]})
    sample = pl.DataFrame({"index": [7], "ingredients": ["2 eggs\n1 cup sugar\n"]})
    best = profiling.best_tasteset_matches(sample, tasteset).row(0, named=True)
    assert (best["index"], best["tasteset_id"], best["score"]) == (7, 11, 1.0)


def test_every_heatmap_column_has_a_definition():
    lines = pl.DataFrame({"domain": ["a"], "line": ["1 cup sugar"]})
    heatmap_columns = [
        c
        for table in (profiling.notation_table(lines), profiling.unit_coverage_table(lines))
        for c in table.columns
        if c not in ("domain", "lines")
    ]
    assert list(profiling.NOTATION_DEFINITIONS) == heatmap_columns
