from difflib import SequenceMatcher
from pathlib import Path

import polars as pl

from src import io

DOMAIN_RE = r"^(?:[a-z][a-z0-9+.\-]*://)?(?:[^@/]*@)?([^/:?#]+)"

UNICODE_FRACTIONS = "½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞"

NOTATION_PATTERNS = {
    # US volume units
    "c.": r"(?i)[\d)]\s*c\.?(?:\s|$)",
    "cup": r"(?i)\bcups?\b",
    "tsp.": r"(?i)\btsps?\b",
    "teaspoon": r"(?i)\bteaspoons?\b",
    # US weight units
    "oz.": r"(?i)\b(?:oz|ounces?)\b",
    "lb.": r"(?i)\b(?:lbs?|pounds?)\b",
    # Metric units
    "g/kg/ml/l": r"(?i)\b\d+(?:\.\d+)?\s?(?:g|kg|ml|l)\b",
    "gram/milliliter": r"(?i)\b(?:(?:kilo)?grams?|millilit(?:er|re)s?)\b",
    # Number forms
    "slash fraction": r"\d+/\d+",
    "mixed number": r"\d+[\s-]+\d+/\d+",
    "decimal": r"\d*\.\d+",
    "parenthesized package size": r"(?i)\d\s*\(\s*[\d./\s-]+(?:oz|ounces?|lbs?|pounds?|g|kg|grams?|ml|l|fl)\b",
}

UNIT_PATTERN = (
    r"(?i)\b(?:cups?|tablespoons?|tbsps?|tbls?|teaspoons?|tsps?|ounces?|oz|pounds?|lbs?|pints?|pts?|quarts?|qts?"
    r"|gallons?|gals?|(?:kilo|milli)?grams?|kg|mg|(?:milli|deci|centi)?lit(?:er|re)s?|ml|dl|cl|pinch(?:es)?|dash(?:es)?)\b"
    # Single-letter abbreviations only right after a number, e.g. "1 c. sugar", "2 T butter", "500g flour".
    r"|[\d)]\s*(?:c|t|g|l)\b"
)


def write_regex_latex_table(
    path: Path = io.TABLES_DIR / "notation_patterns.tex",
    labels: dict[str, str] | None = None,
    caption: str = "",
    label: str = "",
) -> None:
    """Write the notation patterns and the unit pattern as a LaTeX longtable, one row per pattern;
    labels renames the notations, caption and label are LaTeX passed through as is."""
    labels = labels or {}
    patterns = {**NOTATION_PATTERNS, "unit": UNIT_PATTERN}
    df = pl.DataFrame(
        {
            "jelölés": [labels.get(k, k) for k in patterns],
            "reguláris kifejezés": list(patterns.values()),
        }
    )
    io.write_tex_longtable(
        df,
        path,
        caption=caption,
        label=label,
        align=r"l>{\raggedright\arraybackslash}p{0.65\textwidth}",
        monospace=("reguláris kifejezés",),
    )


# Minimum two-way line coverage for two recipes to count as the same recipe. Chosen by inspecting pairs:
# below 0.75 the pairs are unrelated recipes sharing generic lines, 0.75-0.8 is mixed, above 0.8 they are
# copies with reworded lines (e.g. "1 package cake mix" -> "16.5 ounces cake mix").
COLLISION_THRESHOLD = 0.8


def add_domain(df: pl.DataFrame, link_col: str = "link") -> pl.DataFrame:
    """Get the domain from the link field.
    Rule: turn lowercase, get host section, remove www."""
    return df.with_columns(
        pl.col(link_col)
        .str.strip_chars()
        .str.to_lowercase()
        .str.extract(DOMAIN_RE, 1)
        .str.strip_prefix("www.")
        .alias("domain")
    )


def ingredient_lines(df: pl.DataFrame) -> pl.DataFrame:
    """One row per ingredient line with its domain."""
    return (
        df.select(
            "domain",
            pl.col("ingredients").str.json_decode(pl.List(pl.String)).alias("line"),
        )
        .explode("line", empty_as_null=True)
        .drop_nulls("line")
    )


def top_counts(df: pl.DataFrame, col: str, n: int = 10) -> pl.DataFrame:
    """The n most frequent values of col, the rest summed into "other", with percentages."""
    counts = df[col].value_counts(sort=True)
    return pl.concat(
        [
            counts.head(n),
            pl.DataFrame(
                {col: ["other"], "count": [counts["count"][n:].sum()]},
                schema=counts.schema,
            ),
        ]
    ).with_columns(
        (pl.col("count") / pl.col("count").sum() * 100).round(2).alias("percent")
    )


def share_table(lines: pl.DataFrame, exprs: dict[str, pl.Expr]) -> pl.DataFrame:
    """Share of lines (%) matching each boolean expression per domain,
    preceded by a line-weighted corpus row and an unweighted mean of the domains."""
    aggs = [
        pl.len().alias("lines"),
        *[(e.mean() * 100).round(1).alias(label) for label, e in exprs.items()],
    ]
    by_site = lines.group_by("domain").agg(aggs).sort("lines", descending=True)
    corpus = lines.select(pl.lit("ALL (line-weighted)").alias("domain"), *aggs)
    site_mean = by_site.select(
        pl.lit("site mean (unweighted)").alias("domain"),
        pl.col("lines").sum(),
        pl.exclude("domain", "lines").mean().round(1),
    )
    return pl.concat([corpus, site_mean, by_site], how="vertical_relaxed")


def notation_table(lines: pl.DataFrame) -> pl.DataFrame:
    return share_table(
        lines,
        {
            label: pl.col("line").str.contains(p)
            for label, p in NOTATION_PATTERNS.items()
        },
    )


def unit_coverage_table(lines: pl.DataFrame) -> pl.DataFrame:
    return share_table(
        lines,
        {
            "no unit": ~pl.col("line").str.contains(UNIT_PATTERN),
            "no number": ~pl.col("line").str.contains(f"[\\d{UNICODE_FRACTIONS}]"),
        },
    )


def normalize_line(line: pl.Expr) -> pl.Expr:
    """Matching key of an ingredient line: Unicode fractions spelled out, lowercase, punctuation dropped,
    e.g. "1½ cups all-purpose flour (sifted)" -> "1 1/2 cups all purpose flour sifted"."""
    spaced = line.str.replace_all(f"(\\d)([{UNICODE_FRACTIONS}])", "$1 $2")
    # NFKC turns "½" into "1⁄2" with a fraction slash.
    slashed = spaced.str.normalize("NFKC").str.replace_all("⁄", "/")
    words = slashed.str.to_lowercase().str.replace_all(r"[^a-z0-9/ ]", " ")
    return words.str.replace_all(r"\s+", " ").str.strip_chars()


def recipe_line_sets(df: pl.DataFrame, id_col: str, lines: pl.Expr) -> pl.DataFrame:
    """One row per distinct normalized line of each recipe; lines is a list-of-strings expression."""
    return (
        df.select(id_col, lines.alias("line"))
        .explode("line", empty_as_null=True)
        .drop_nulls("line")
        .with_columns(normalize_line(pl.col("line")))
        .filter(pl.col("line") != "")
        .unique(maintain_order=True)
    )


def line_coverage(a: list[str], b: list[str]) -> float:
    """Mean over the lines of a of their best similarity (0-1) to a line of b."""
    return sum(max(SequenceMatcher(None, x, y).ratio() for y in b) for x in a) / len(a)


def recipe_collisions(
    query: pl.DataFrame, corpus: pl.DataFrame, n_candidates: int = 10
) -> pl.DataFrame:
    """The most similar corpus recipe for every query recipe that shares at least one line with the corpus.
    Inputs are recipe_line_sets with id columns "query_id" and "index". The candidates are the corpus recipes
    sharing the most exact lines; they are scored by line coverage in both directions, and score is the lower
    one, so that a long corpus recipe does not match a short query just by containing generic lines ("2 eggs")."""
    candidates = (
        query.join(corpus, on="line")
        .group_by("query_id", "index")
        .len("shared")
        .sort("shared", descending=True)
        .group_by("query_id", maintain_order=True)
        .head(n_candidates)
    )
    query_lines = dict(query.group_by("query_id").agg("line").iter_rows())
    corpus_lines = dict(
        corpus.join(candidates.select("index").unique(), on="index")
        .group_by("index")
        .agg("line")
        .iter_rows()
    )
    coverages = [
        (
            line_coverage(query_lines[q], corpus_lines[c]),
            line_coverage(corpus_lines[c], query_lines[q]),
        )
        for q, c in candidates.select("query_id", "index").iter_rows()
    ]
    scored = candidates.hstack(
        pl.DataFrame(coverages, schema=["query_cov", "corpus_cov"], orient="row")
    )
    return (
        scored.with_columns(pl.min_horizontal("query_cov", "corpus_cov").alias("score"))
        .sort("score", "shared", descending=True)
        .group_by("query_id", maintain_order=True)
        .first()
        .sort("query_id")
    )
