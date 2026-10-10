import re
import polars as pl

_FRACTION_CODES = {
    "12": "1/2",
    "13": "1/3",
    "23": "2/3",
    "14": "1/4",
    "34": "3/4",
    "15": "1/5",
    "25": "2/5",
    "35": "3/5",
    "45": "4/5",
    "16": "1/6",
    "56": "5/6",
    "18": "1/8",
    "38": "3/8",
    "58": "5/8",
    "78": "7/8",
}

_UNIT_WORDS = (
    r"cups?|c\.|teaspoons?|tsp\.?|tablespoons?|tbsp\.?|"
    r"ounces?|oz\.?|pounds?|lbs?\.?|quarts?|qt\.?|pints?|gallons?|gal\.?"
)

# The "&frac" prefix survived (with or without a leftover space, with or
# without the trailing ";"). This is unambiguous -- "&frac" never occurs
# by coincidence in ingredient text -- so it's safe to auto-fix anywhere.
_FRAC_REMNANT_RE = re.compile(r"&frac\s*([0-9])([0-9]);?")

# A bare two-digit run matching one of the 15 fraction codes, immediately
# followed by a unit word
_COLLAPSED_CANDIDATE_RE = re.compile(
    rf"(?<![\d/])([0-9]{{2}})(?!\d)(\s+(?:{_UNIT_WORDS}))\b", re.IGNORECASE
)


def fix_frac_entity_remnants(text: str) -> str:
    """
    Reconstructs vulgar fractions from a literal "&frac" HTML-entity
    remnant (e.g. "&frac 34 cup" -> "3/4 cup").
    """

    def _sub(m: re.Match) -> str:
        code = m.group(1) + m.group(2)
        if code in _FRACTION_CODES:
            return _FRACTION_CODES[code]
        return m.group(0)

    return _FRAC_REMNANT_RE.sub(_sub, text)


def find_collapsed_fraction_candidates(text: str) -> list[str]:
    """
    Flags (but does not rewrite) two-digit runs that *could* be a
    collapsed vulgar fraction missing its "/" (e.g. "12 cup" for "1/2
    cup").
    """
    return [
        m.group(0)
        for m in _COLLAPSED_CANDIDATE_RE.finditer(text)
        if m.group(1) in _FRACTION_CODES
    ]


TEXT_COLUMNS = ("title", "ingredients", "directions")


def fix_frac_entity_remnants_expr(col: str) -> pl.Expr:
    """Vectorized fix_frac_entity_remnants for a string column."""
    expr = pl.col(col)
    for code, fraction in _FRACTION_CODES.items():
        expr = expr.str.replace_all(rf"&frac\s*{code[0]}{code[1]};?", fraction)
    return expr


def clean_corpus(df: pl.DataFrame) -> pl.DataFrame:
    """
    Raw RecipeNLG -> cleaned corpus.
    """
    return df.with_row_index().with_columns(
        fix_frac_entity_remnants_expr(c) for c in TEXT_COLUMNS
    )
