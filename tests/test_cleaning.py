import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cleaning import (
    COLLAPSED_FRACTION_PATTERN,
    clean_corpus,
    clean_line,
    decode_entities,
    ingredient_changes,
    split_ingredients,
    to_tasteset_format,
)


def collapsed_codes(*lines: str) -> list[str | None]:
    return pl.Series(lines).str.extract(COLLAPSED_FRACTION_PATTERN, 1).to_list()


def cleaned(*lines: str, recipes1m: bool = False, recipes_plus: bool = False) -> list[str]:
    """Entities are decoded first, as in clean_corpus."""
    decoded = [decode_entities(line) for line in lines]
    return pl.DataFrame({"line": decoded}).select(
        clean_line(pl.col("line"), recipes1m=recipes1m, recipes_plus=recipes_plus)
    )["line"].to_list()


def test_collapsed_candidates_flag_fraction_codes():
    assert collapsed_codes("12 cup sugar", "34 tsp. salt", "- 14 c. milk") == ["12", "34", "14"]


def test_collapsed_candidates_ignore_correct_fractions():
    # must not flag the "16" inside an already-correct "1/16 tsp."
    assert collapsed_codes("1/16 tsp. salt") == [None]


def test_collapsed_candidates_skip_brackets():
    # "(12 lb)" and "(12 cups)" are package sizes and equivalents
    assert collapsed_codes("1 (12 lb) turkey", "3 quarts (12 cups) water") == [None, None]


def test_collapsed_candidates_skip_small_units():
    # two-digit ounces and grams are usually real amounts, so they are not candidates
    assert collapsed_codes("1 (16 oz.) can tomatoes", "12 ounces cheese", "12 g sugar", "14 ml cream") == [None] * 4


def test_collapsed_candidates_skip_unrelated_and_three_digit_numbers():
    # "24" and "10" aren't among the 15 HTML fraction codes; "112" is a collapsed mixed number, not a fraction
    assert collapsed_codes("24 oz tomatoes", "10 cups water", "112 cups flour") == [None, None, None]


def test_recipes1m_slash_loss_is_fixed():
    assert cleaned(
        "12 cup butter",
        "34 Teaspoon salt",
        "14-12 teaspoon cayenne pepper",
        "1 12 cups milk",
        "2 14 c. flour",
        "112 cups flour",
        "1/3 cup light brown sugar or 13 cup dark brown sugar",
        "2 1/4 teaspoons fast rising yeast or 2 14 teaspoons instant yeast",
        "34 lb lump crabmeat",
        "12 kg minced beef",
        "34 liter half-and-half cream",
        "1 12 pounds ground beef",
        "1/4-1/2 cup buttermilk or 14-12 cup water",
        recipes1m=True,
    ) == [
        "1/2 cup butter",
        "3/4 Teaspoon salt",
        "1/4-1/2 teaspoon cayenne pepper",
        "1 1/2 cups milk",
        "2 1/4 c. flour",
        "1 1/2 cups flour",
        "1/3 cup light brown sugar or 1/3 cup dark brown sugar",
        "2 1/4 teaspoons fast rising yeast or 2 1/4 teaspoons instant yeast",
        "3/4 lb lump crabmeat",
        "1/2 kg minced beef",
        "3/4 liter half-and-half cream",
        "1 1/2 pounds ground beef",
        "1/4-1/2 cup buttermilk or 1/4-1/2 cup water",
    ]


def test_real_two_digit_amounts_are_kept():
    lines = (
        "12 cups chicken stock",  # plural: a real amount
        "12 tablespoons (1 1/2 sticks) butter",
        "16 cup muffin tin",  # sixths are never rewritten
        "1 pound kale (12 cup)",  # not at the line start
        "12 tsp salt",  # abbreviations are ambiguous
        "12 ounces cheese",  # ounces, grams and millilitres are real amounts
        "12 g sugar",
        "14 ml heavy cream",
        "12 lbs turkey",  # plural pounds can be real
        "1 cup broth or 12 cups water",  # bare plural after "or"
        "1 1/2 sticks or 12 tablespoons butter",
    )
    assert cleaned(*lines, recipes1m=True) == list(lines)


def test_slash_loss_is_kept_outside_recipes1m():
    assert cleaned("12 cup butter", "1 12 cups milk") == ["12 cup butter", "1 12 cups milk"]


def test_recipes_plus_none_placeholders_are_removed():
    assert cleaned(
        "1 None onion, peeled and finely diced",
        "None None vegetable oil, to shallow-fry",
        "Pinch None ground nutmeg",
        "None Pinch paprika",
        "1 3/4 None sweet potatoes, washed",
        "1 None 14 oz package tagliatelle",
        "1 1/4 lbs None small potatoes, peeled and halved",
        "None None",
        recipes_plus=True,
    ) == [
        "1 onion, peeled and finely diced",
        "vegetable oil, to shallow-fry",
        "Pinch ground nutmeg",
        "Pinch paprika",
        "1 3/4 sweet potatoes, washed",
        "1 14 oz package tagliatelle",
        "1 1/4 lbs small potatoes, peeled and halved",
        "",
    ]


def test_none_is_kept_outside_recipes_plus():
    lines = ("1 None onion", "salt (None if salted butter)", "Nonesuch mincemeat")
    assert cleaned(*lines) == list(lines)
    # only the template's capitalised word is a placeholder
    assert cleaned("Nonesuch mincemeat", "salt, or none", recipes_plus=True) == ["Nonesuch mincemeat", "salt, or none"]


def test_line_fixes():
    assert cleaned(
        "salt &amp; pepper",
        "1/4 cup &quot;pure&quot; maple syrup",
        "warm milk (70&deg to 80&degF)",
        "half&half",
        "&lt;em&gt;Hot chicken&lt;/em&gt;",
        "Basic B&eacute;chamel",
        "NESTL&Eacute;®",
        "M&M's&Reg; candies",
        "jalape&ntilde o pepper",
        "Vanilla Cr&egrave;me",
        "salt &amp;amp;amp; pepper",
        "1 &amp;frac12; cup",
        "1&nbsp;cup",
        "M&Ms",
        "half&half",
        "&parsley",
        "1/2 cup mixed (white&regular) cheddar",
        "Haemul Pajeon (&#4",
        "salt&amp;pepper",
        "1 onion sliced; S&P; 2 pounds pork",
        "1/4 cup pine nuts, <epi recipelink=\"\" id=\"105622\">toasted</epi>",
        "1\\4 C. Sugar",
        "11/2 cups flour",
        "cut into 21/2-inch pieces",
        "an 81/2x41/2x21/2-inch loaf pan",
        "\t1/2 cup diced red onion ",
    ) == [
        "salt & pepper",
        '1/4 cup "pure" maple syrup',
        "warm milk (70° to 80°F)",
        "half&half",
        "Hot chicken",
        "Basic Béchamel",
        "NESTLÉ®",
        "M&M's® candies",
        "jalapeñ o pepper",
        "Vanilla Crème",
        "salt & pepper",
        "1 1/2 cup",
        "1 cup",
        "M&Ms",
        "half&half",
        "&parsley",
        "1/2 cup mixed (white&regular) cheddar",
        "Haemul Pajeon (&#4",
        "salt&pepper",
        "1 onion sliced; S&P; 2 pounds pork",
        "1/4 cup pine nuts, toasted",
        "1/4 C. Sugar",
        "1 1/2 cups flour",
        "cut into 2 1/2-inch pieces",
        "an 8 1/2x4 1/2x2 1/2-inch loaf pan",
        "1/2 cup diced red onion",
    ]


def test_line_fixes_keep_real_fractions_and_numbers():
    lines = (
        "1/2 cup sugar",
        "1 1/2 cups flour",
        "1-1/2 teaspoons salt",
        "1/16 tsp. salt",
        "350 degrees",
        "11/16 inch",
        "no salt <I.e. butter ect.>",
    )
    assert cleaned(*lines) == list(lines)


def test_clean_corpus_keeps_rows_and_valid_json():
    raw = pl.DataFrame(
        {
            "title": ["Mac &amp; Cheese", "Toast", "Toast", "Toast"],
            "ingredients": [
                json.dumps(["12 cup milk", "&nbsp", "1&#8260;2 tsp salt", "a &#34;quoted&#34; word", "TEA&amp;#150;HONEY"]),
                json.dumps(["2 slices bread"]),
                json.dumps(["2 None green onions", "None None Green salad, to serve"]),
                json.dumps(["2 None green onions"]),
            ],
            "source": ["Recipes1M", "Gathered", "Gathered", "Gathered"],
            "link": ["www.food.com/a", "www.food.com/b", "www.recipes-plus.com/recipes/c", "www.food.com/d"],
        }
    ).with_row_index()
    clean = clean_corpus(raw)
    assert clean["index"].to_list() == [0, 1, 2, 3]
    assert clean["title"].to_list() == ["Mac & Cheese", "Toast", "Toast", "Toast"]
    assert json.loads(clean["ingredients"][0]) == ["1/2 cup milk", "1/2 tsp salt", 'a "quoted" word', "TEA–HONEY"]
    assert json.loads(clean["ingredients"][2]) == ["2 green onions", "Green salad, to serve"]
    # unchanged rows keep their exact text, and "None" is only removed on recipes-plus.com
    assert clean["ingredients"][1] == raw["ingredients"][1]
    assert clean["ingredients"][3] == raw["ingredients"][3]


def test_ingredient_changes_counts_recipes_and_lines():
    raw = pl.DataFrame({
        "title": ["A", "B"],
        "ingredients": [
            # one fixed line, one dropped empty line, one unchanged line repeated
            json.dumps(["12 cup milk", "", "salt", "salt"]),
            json.dumps(["2 eggs"]),
        ],
        "source": ["Recipes1M", "Gathered"],
        "link": ["www.food.com/a", "www.food.com/b"],
    }).with_row_index()
    clean = clean_corpus(raw)
    assert ingredient_changes(raw, clean) == {"recipes": 1, "all recipes": 2, "lines": 2, "all lines": 5}


def test_to_tasteset_format_writes_a_block_that_splits_back_into_the_lines():
    df = pl.DataFrame({"ingredients": [
        json.dumps(["2 celery stalks, thinly sliced\non a bias", 'a "quoted" word', "1 clove garlic \r\n 1 tsp paprika"]),
        json.dumps(["2 eggs"]),
    ]})
    block = to_tasteset_format(df)
    # every line ends in "\n" as in TASTEset, and breaks inside a line become a space
    assert block["ingredients"].to_list() == [
        '2 celery stalks, thinly sliced on a bias\na "quoted" word\n1 clove garlic 1 tsp paprika\n',
        "2 eggs\n",
    ]
    assert block.select(split_ingredients(pl.col("ingredients")))["ingredients"].to_list() == [
        ["2 celery stalks, thinly sliced on a bias", 'a "quoted" word', "1 clove garlic 1 tsp paprika"],
        ["2 eggs"],
    ]
