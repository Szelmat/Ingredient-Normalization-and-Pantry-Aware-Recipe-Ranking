import html
import html.entities
import json
import re
from collections.abc import Iterable

import polars as pl

# The 15 HTML fraction entities, &frac12; ... &frac78;
FRACTION_CODES = (
    "12",
    "13",
    "23",
    "14",
    "34",
    "15",
    "25",
    "35",
    "45",
    "16",
    "56",
    "18",
    "38",
    "58",
    "78",
)
# Halves, thirds, quarters and eighths. Fifths and sixths are left alone, "15 cups" is usually meant literally.
COOKING_CODES = ("12", "13", "23", "14", "34", "18", "38", "58", "78")
_CODES = "|".join(COOKING_CODES)

# Units where a two-digit amount is usually a fraction that lost its "/". Not ounce, g, ml or mg:
# "12 oz cream cheese" and "12 g sugar" are real amounts.
CANDIDATE_UNITS = (
    r"cups?|c\.|teaspoons?|tsp\.?|tablespoons?|tbsp\.?|"
    r"quarts?|qt\.?|pints?|gallons?|gal\.?|"
    r"pounds?|lbs?\.?|kg|kilograms?|lit(?:er|re)s?"
)
# Real two-digit amounts take the plural ("12 cups stock"), a collapsed fraction the singular ("12 cup").
SINGULAR_UNITS = r"cup|teaspoon|tablespoon|quart|pint|gallon|pound|kilogram|liter|litre"
# Abbreviations written the same for one and many ("12 kg"), so the plural tells nothing. They are rewritten
# because before them a two-digit amount is almost always a fraction code (see notebook 02).
SAME_FORM_UNITS = r"lb|kg"
# The units a bare fraction code is rewritten before.
REWRITE_UNITS = rf"{SINGULAR_UNITS}|{SAME_FORM_UNITS}"

# Where a bare amount can start: not inside a number ("1/16", "2.12") and not in brackets, where "(12 cups)"
# is usually a real equivalent. Polars has no lookbehind, so the preceding character is part of the match.
AMOUNT_START = r"(?:^|[^\d/.,(])"

# A fraction that lost its "/" ("12 cup" for "1/2 cup"), only counted. Wider than what is fixed.
COLLAPSED_FRACTION_PATTERN = (
    rf"(?i){AMOUNT_START}({_CODES})\s*(?:{CANDIDATE_UNITS})(?:[^a-z]|$)"
)

TEXT_COLUMNS = ("title", "ingredients")


def _code(group: int) -> str:
    """Replacement that marks the fraction code in a group, for expand_fraction_codes."""
    return f"\x00${{{group}}}\x00"


# HTML-coded fractions (eg. &frac12; or &frac34 or &frac 13;)
FRAC_ENTITY_PATTERN = rf"&frac\s*({'|'.join(FRACTION_CODES)});?"

# Anything that looks like an HTML entity, also double escaped ("&amp;#150;").
# Only what html.unescape knows is decoded, so "M&Ms" and "half&half" stay.
ENTITY_PATTERN = r"&(?:amp;)*(?:#\d+|#[xX][0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]*);?"


def decode_entity(entity: str) -> str:
    """Decodes one entity with html.unescape. &frac is left to its own fix, which writes 1/2 instead of ½."""
    original = entity
    # "&amp;lt;" -> "&lt;"
    while entity.startswith("&amp;") and entity != "&amp;":
        entity = "&" + entity[len("&amp;"):]
    if entity.startswith("&frac"):
        return entity

    name = entity[1:].removesuffix(";")
    known = name in html.entities.html5 or name.lower() in html.entities.html5
    # Without ";" only a whole name, so "white&regular" stays. "&degF" is a temperature.
    if not entity.endswith(";") and not name.startswith("#") and not known and not re.fullmatch(r"(?i)deg[CF]", name):
        return entity

    decoded = html.unescape(entity)
    # "&Reg;" in the wrong case
    if decoded == entity and html.unescape(entity.lower()) != entity.lower():
        decoded = html.unescape(entity.lower())
    decoded = decoded.replace("\xa0", " ")
    # Invalid references ("&#4") give "" or "\ufffd"
    if not decoded or not decoded.isprintable() or "\ufffd" in decoded:
        return original
    return decoded


def decode_entities(text: str) -> str:
    return re.sub(ENTITY_PATTERN, lambda m: decode_entity(m[0]), text)

# Applied to every line of every source, in this order, after the entities are decoded ("&lt;em&gt;").
LINE_FIXES = {
    # "<I.e. butter ect.>" is not a tag
    "HTML tag": (
        r"(?i)</?(?:epi(?::recipelink)?|a|span|p|img)(?:\s[^>]*)?>|</?(?:b|i|em|strong|br)\s*/?>",
        " ",
    ),
    # "1\2", and the fraction slash of "1&#8260;2"
    "backslash fraction": (r"(\d)(?:\\|⁄)(\d)", "${1}/${2}"),
    # "11/2 cups" -> "1 1/2 cups"
    "glued mixed number": (
        r"(^|[^\d/.,])([1-9])(1/[2348]|2/3|3/[48]|[57]/8)(\D|$)",
        "${1}${2} ${3}${4}",
    ),
    "repeated whitespace": (r"\s{2,}", " "),
}

# Fractions that lost their "/", fixed only in Recipes1M ingredient lines, at the line start or after "or".
# Elsewhere "12 cups" is just as likely to be a real amount.
RECIPES1M_FIXES = {
    # "12 cup butter" -> "1/2 cup butter"
    "line-start fraction code": (
        rf"(?i)^({_CODES})(\s*(?:{REWRITE_UNITS})\b)",
        f"{_code(1)}${{2}}",
    ),
    # "14-12 teaspoon" -> "1/4-1/2 teaspoon", also after "or"
    "fraction code range": (
        rf"(?i)(^|\bor\s+)({_CODES})-({_CODES})(\s*(?:{REWRITE_UNITS})\b)",
        f"${{1}}{_code(2)}-{_code(3)}${{4}}",
    ),
    # "1 12 cups milk" -> "1 1/2 cups milk"
    # Also after "or": "1 1/2 cups bread flour or 1 12 cups all-purpose flour".
    "mixed number without slash": (
        rf"(?i)(^|\bor\s+)([1-9])\s+({_CODES})(\s*(?:{CANDIDATE_UNITS})(?:[^a-z]|$))",
        f"${{1}}${{2}} {_code(3)}${{4}}",
    ),
    # "112 cups flour" -> "1 1/2 cups flour"
    "line-start collapsed mixed number": (
        rf"(?i)^([1-9])({_CODES})(\s*(?:{CANDIDATE_UNITS})(?:[^a-z]|$))",
        f"${{1}} {_code(2)}${{3}}",
    ),
    # "1/2 cup butter or 12 cup margarine" -> "... or 1/2 cup margarine"
    "alternative after or": (
        rf"(?i)\b(or\s+)({_CODES})(\s*(?:{REWRITE_UNITS})\b)",
        f"${{1}}{_code(2)}${{3}}",
    ),
}


# recipes-plus.com writes an empty quantity or unit of its template as "None" ("1 None onion",
# "None None olive oil", "Pinch None paprika"). Fixed only there, elsewhere "None" can be real text.
RECIPES_PLUS_LINK = r"(?i)^(?:https?://)?(?:www\.)?recipes-plus\.com(?:/|$)"
# Run before the whitespace fixes, which remove the spaces left behind.
NONE_PLACEHOLDER_FIX = (r"(^|\s)None\b", "${1}")


def apply_fixes(text: pl.Expr, fixes: Iterable[tuple[str, str]]) -> pl.Expr:
    for pattern, replacement in fixes:
        text = text.str.replace_all(pattern, replacement)
    return text


def expand_fraction_codes(text: pl.Expr) -> pl.Expr:
    return text.str.replace_all(r"\x00(\d)(\d)\x00", "${1}/${2}")


def clean_line(line: pl.Expr, recipes1m: bool = False, recipes_plus: bool = False) -> pl.Expr:
    if recipes_plus:
        line = apply_fixes(line, [NONE_PLACEHOLDER_FIX])
    line = line.str.replace_all(r"(\d)&frac", "${1} &frac").str.replace_all(
        FRAC_ENTITY_PATTERN, _code(1)
    )
    # The glued mixed number fix runs twice, because in "81/2x41/2" the first match eats the "x".
    line = apply_fixes(line, [*LINE_FIXES.values(), LINE_FIXES["glued mixed number"]])
    line = line.str.strip_chars()
    if recipes1m:
        # Add the slash-loss rule on top
        line = apply_fixes(line, RECIPES1M_FIXES.values())
    return expand_fraction_codes(line)


def decode_column_entities(df: pl.DataFrame, col: str) -> pl.DataFrame:
    """decode_entities on a text or JSON list column, in Python, so only on the rows that may have an entity.
    In JSON the decoded text is escaped again, so that "&quot;" stays valid JSON."""
    if col == "ingredients":
        decode = lambda s: re.sub(ENTITY_PATTERN, lambda m: json.dumps(decode_entity(m[0]))[1:-1], s)  # noqa: E731
    else:
        decode = decode_entities
    fixed = df.filter(pl.col(col).str.contains(ENTITY_PATTERN)).select(
        "index", pl.col(col).map_elements(decode, return_dtype=pl.String)
    )
    return df.update(fixed, on="index")


def clean_ingredients(df: pl.DataFrame) -> pl.DataFrame:
    """Cleans each ingredient line and drops the empty ones.
    Only changed rows are re-encoded; json.dumps gives back the raw format exactly."""
    lines = pl.col("ingredients").str.json_decode(pl.List(pl.String))
    cleaned = (
        pl.when(pl.col("source") == "Recipes1M")
        .then(lines.list.eval(clean_line(pl.element(), recipes1m=True)))
        .when(pl.col("link").str.contains(RECIPES_PLUS_LINK))
        .then(lines.list.eval(clean_line(pl.element(), recipes_plus=True)))
        .otherwise(lines.list.eval(clean_line(pl.element())))
        .list.eval(pl.element().filter(pl.element() != ""))
    )
    reencoded = (
        df.select("index", lines.alias("before"), cleaned.alias("ingredients"))
        .filter(pl.col("ingredients") != pl.col("before"))
        .select(
            "index",
            pl.col("ingredients").map_elements(
                lambda x: json.dumps(list(x)), return_dtype=pl.String
            ),
        )
    )
    return df.update(reencoded, on="index")


def ingredient_changes(raw: pl.DataFrame, clean: pl.DataFrame) -> dict[str, int]:
    """Recipes and ingredient lines that cleaning changed, with their totals; clean is clean_corpus(raw).
    A line is unchanged if the same line is still in the cleaned recipe, so dropped empty lines count as changed."""
    changed = raw.filter(raw["ingredients"] != clean["ingredients"])

    def line_counts(df: pl.DataFrame) -> pl.DataFrame:
        return (
            df.select(
                "index",
                pl.col("ingredients").str.json_decode(pl.List(pl.String)).alias("line"),
            )
            .explode("line", empty_as_null=True)
            .drop_nulls("line")
            .group_by("index", "line")
            .len()
        )

    before = line_counts(changed)
    after = line_counts(clean.join(changed.select("index"), on="index"))
    kept = (
        before.join(after, on=["index", "line"])
        .select(pl.min_horizontal("len", "len_right").sum())
        .item()
    )
    return {
        "recipes": changed.height,
        "all recipes": raw.height,
        "lines": before["len"].sum() - kept,
        "all lines": raw.select(
            pl.col("ingredients").str.json_decode(pl.List(pl.String)).list.len().sum()
        ).item(),
    }


def clean_corpus(df: pl.DataFrame) -> pl.DataFrame:
    """Raw RecipeNLG with its row "index" -> cleaned corpus. Never drops or reorders rows."""
    for col in TEXT_COLUMNS:
        df = decode_column_entities(df, col)
    return clean_ingredients(df.with_columns(clean_line(pl.col("title"))))


# A line break inside a scraped line, mostly a continuation ("2 celery stalks, thinly sliced\non a bias").
EMBEDDED_LINE_BREAK = r"\s*[\r\n]+\s*"


def tasteset_line(line: pl.Expr) -> pl.Expr:
    """An ingredient line as it is in a TASTEset block: on one line, ending in "\\n"."""
    return line.str.replace_all(EMBEDDED_LINE_BREAK, " ").str.strip_chars() + "\n"


def to_tasteset_format(df: pl.DataFrame) -> pl.DataFrame:
    """The JSON list of ingredient lines -> one block of lines as in TASTEset, so the extraction models get the
    text they were trained on. Run after ingredient_changes: it changes every recipe, so it is not counted as cleaning."""
    lines = pl.col("ingredients").str.json_decode(pl.List(pl.String))
    return df.with_columns(lines.list.eval(tasteset_line(pl.element())).list.join(""))


def split_ingredients(block: pl.Expr) -> pl.Expr:
    """The lines of an ingredient block in TASTEset's format."""
    return block.str.strip_chars_end("\n").str.split("\n")
