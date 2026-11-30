import sys
from pathlib import Path

import pytest

# Add project root (parent of tests/) to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import ingredient_parser_baseline as ipb
from src.ingredient_parser_baseline import Token


def texts(line, tokens):
    return [line[span[0]:span[1]] if span else None for span in ipb.align_tokens(line, tokens)]


@pytest.mark.parametrize("token, expected", [("#1$2", "1/2"), ("1#1$2", "1 1/2"), ("#1$2-1", "1/2-1"), ("cup", "cup")])
def test_surface_form_undoes_fraction_encoding(token, expected):
    assert ipb._surface_form(token) == expected


def test_singularised_tokens_cover_the_original_plural():
    line = "2 cups bay leaves"
    assert texts(line, ["2", "cup", "bay", "leaf"]) == ["2", "cups", "bay", "leaves"]


def test_fractions_map_back_to_the_written_fraction():
    line = "1 1/2 tsp. salt"
    assert texts(line, ["1#1$2", "tsp", "salt"]) == ["1 1/2", "tsp.", "salt"]


def test_unit_keeps_the_period_the_parser_stripped():
    line = "1 tsp. salt."
    assert texts(line, ["1", "tsp", "salt", "."]) == ["1", "tsp.", "salt", "."]


def test_collapsed_range_takes_the_whole_written_range():
    line = "1 pork roast (3 to 4 pounds)"
    assert texts(line, ["1", "pork", "roast", "(", "3-4", "pound", ")"]) == \
        ["1", "pork", "roast", "(", "3 to 4", "pounds", ")"]


def test_punctuation_does_not_grow_over_a_neighbouring_word():
    line = "(3 pounds)"
    assert texts(line, ["(", "3", "pound", ")"]) == ["(", "3", "pounds", ")"]


def test_unit_split_from_quantity_stays_separate():
    line = "100g flour"
    assert texts(line, ["100", "g", "flour"]) == ["100", "g", "flour"]


def tok(line, word, label, start=0):
    i = line.index(word, start)
    return Token(start=i, end=i + len(word), text=word, label=label, score=1.0)


def test_merges_runs_and_maps_labels():
    line = "2 cups crab legs, small"
    tokens = [tok(line, "2", "QTY"), tok(line, "cups", "UNIT"), tok(line, "crab", "B_NAME_TOK"),
              tok(line, "legs", "I_NAME_TOK"), tok(line, ",", "PUNC"), tok(line, "small", "SIZE")]
    spans = ipb.tokens_to_spans(line, tokens)
    assert [(s["text"], s["label"]) for s in spans] == [
        ("2", "QUANTITY"), ("cups", "UNIT"), ("crab legs", "FOOD"), ("small", "PHYSICAL_QUALITY")]


def test_conjunction_splits_process_but_not_food():
    line = "macaroni and cheese, cooked and chopped"
    tokens = [tok(line, "macaroni", "B_NAME_TOK"), tok(line, "and", "I_NAME_TOK"), tok(line, "cheese", "I_NAME_TOK"),
              tok(line, ",", "PUNC"), tok(line, "cooked", "PREP"), tok(line, "and", "PREP", 20),
              tok(line, "chopped", "PREP")]
    spans = ipb.tokens_to_spans(line, tokens)
    assert [(s["text"], s["label"]) for s in spans] == [
        ("macaroni and cheese", "FOOD"), ("cooked", "PROCESS"), ("chopped", "PROCESS")]


def test_period_after_a_unit_joins_the_unit_span():
    line = "1 c. sugar."
    tokens = [tok(line, "1", "QTY"), tok(line, "c", "UNIT"), tok(line, ".", "PUNC"), tok(line, "sugar", "B_NAME_TOK"),
              tok(line, ".", "PUNC", 10)]
    spans = ipb.tokens_to_spans(line, tokens)
    assert [(s["text"], s["label"]) for s in spans] == [("1", "QUANTITY"), ("c.", "UNIT"), ("sugar", "FOOD")]


def test_b_name_tok_starts_a_new_food_span():
    line = "salt pepper"
    spans = ipb.tokens_to_spans(line, [tok(line, "salt", "B_NAME_TOK"), tok(line, "pepper", "B_NAME_TOK")])
    assert [s["text"] for s in spans] == ["salt", "pepper"]


def test_label_recipe_offsets_are_into_the_whole_string():
    ingredients = "2 cups flour\n1 egg\n"
    spans, tokens = ipb.label_recipe(ingredients)
    assert all(ingredients[s["start"]:s["end"]] == s["text"] for s in spans)
    assert ("egg", "FOOD") in [(s["text"], s["label"]) for s in spans]
    assert all(t["start"] is not None for t in tokens)
