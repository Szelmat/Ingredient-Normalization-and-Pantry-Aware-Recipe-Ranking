import ast
import json
import sys
from pathlib import Path

import polars as pl
import pytest

# Add project root (parent of tests/) to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import tasteset

UNTOUCHED = '[{"span": "[(0, 3), ]", "type": "FOOD", "entity": "ice"}]'


@pytest.fixture
def df():
    entities = '[{"span": "[(0, 1), ]", "type": "QUANTITY", "entity": "2"}, ' \
               '{"span": "[(2, 8), ]", "type": "EXCLUSIVE", "entity": "butter"}]'
    return pl.DataFrame({"ingredients": ["2 butter\nsalt", "ice"], "ingredients_entities": [entities, UNTOUCHED]})


def correction(**overrides):
    return {
        "recipe": 0,
        "line": "2 butter",
        "remove": [{"spans": [[2, 8]], "type": "EXCLUSIVE", "text": "butter"}],
        "add": [{"spans": [[2, 8]], "type": "FOOD", "text": "butter"}],
        **overrides,
    }


def test_replaces_the_label_and_leaves_other_recipes_identical(df):
    result = tasteset.apply_corrections(df, [correction()])
    assert json.loads(result["ingredients_entities"][0]) == [
        {"span": "[(0, 1), ]", "type": "QUANTITY", "entity": "2"},
        {"span": "[(2, 8), ]", "type": "FOOD", "entity": "butter"},
    ]
    assert result["ingredients_entities"][1] == UNTOUCHED
    assert result["ingredients"].equals(df["ingredients"])


def test_keeps_entities_ordered_by_offset(df):
    added = {"spans": [[9, 13]], "type": "FOOD", "text": "salt"}
    early = {"spans": [[0, 1]], "type": "QUANTITY", "text": "2"}
    result = tasteset.apply_corrections(df, [correction(line="salt", add=[added, early], remove=[early])])
    assert [e["entity"] for e in json.loads(result["ingredients_entities"][0])] == ["2", "butter", "salt"]


@pytest.mark.parametrize(
    "bad",
    [
        {"line": "no such line"},
        {"add": [{"spans": [[0, 1]], "type": "FOOD", "text": "butter"}]},
        {"remove": [{"spans": [[2, 8]], "type": "FOOD", "text": "butter"}]},
    ],
    ids=["unknown line", "span text mismatch", "entity to remove is missing"],
)
def test_raises_when_a_correction_does_not_match(df, bad):
    with pytest.raises(ValueError):
        tasteset.apply_corrections(df, [correction(**bad)])


def labeled_lines_without_ingredient(df: pl.DataFrame) -> list[tuple[int, str]]:
    """The lines the correction criterion is about: they have labels, but no FOOD or TRADE_NAME."""
    found = []
    for recipe, row in enumerate(df.iter_rows(named=True)):
        types_by_line = {}
        for entity in json.loads(row["ingredients_entities"]):
            for start, _ in ast.literal_eval(entity["span"]):
                types_by_line.setdefault(row["ingredients"].count("\n", 0, start), set()).add(entity["type"])
        lines = row["ingredients"].split("\n")
        found += [(recipe, lines[i]) for i, types in types_by_line.items() if not types & {"FOOD", "TRADE_NAME"}]
    return found


@pytest.mark.skipif(not tasteset.TASTESET_PATH.exists(), reason="data/raw is not in git")
def test_corrections_fix_every_line_matching_the_criterion():
    assert labeled_lines_without_ingredient(tasteset.load_corrected()) == []
