import polars as pl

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
    "gram": r"(?i)\b(?:kilo)?grams?\b",
    "milliliter": r"(?i)\bmillilit(?:er|re)s?\b",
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
        df.select("domain", pl.col("ingredients").str.json_decode(pl.List(pl.String)).alias("line"))
        .explode("line", empty_as_null=True)
        .drop_nulls("line")
    )


def top_counts(df: pl.DataFrame, col: str, n: int = 10) -> pl.DataFrame:
    """The n most frequent values of col, the rest summed into "other", with percentages."""
    counts = df[col].value_counts(sort=True)
    return pl.concat([
        counts.head(n),
        pl.DataFrame({col: ["other"], "count": [counts["count"][n:].sum()]}, schema=counts.schema),
    ]).with_columns((pl.col("count") / pl.col("count").sum() * 100).round(2).alias("percent"))


def share_table(lines: pl.DataFrame, exprs: dict[str, pl.Expr]) -> pl.DataFrame:
    """Share of lines (%) matching each boolean expression per domain,
    preceded by a line-weighted corpus row and an unweighted mean of the domains."""
    aggs = [pl.len().alias("lines"), *[(e.mean() * 100).round(1).alias(label) for label, e in exprs.items()]]
    by_site = lines.group_by("domain").agg(aggs).sort("lines", descending=True)
    corpus = lines.select(pl.lit("ALL (line-weighted)").alias("domain"), *aggs)
    site_mean = by_site.select(
        pl.lit("site mean (unweighted)").alias("domain"),
        pl.col("lines").sum(),
        pl.exclude("domain", "lines").mean().round(1),
    )
    return pl.concat([corpus, site_mean, by_site], how="vertical_relaxed")


def notation_table(lines: pl.DataFrame) -> pl.DataFrame:
    return share_table(lines, {label: pl.col("line").str.contains(p) for label, p in NOTATION_PATTERNS.items()})


def unit_coverage_table(lines: pl.DataFrame) -> pl.DataFrame:
    return share_table(lines, {
        "no unit": ~pl.col("line").str.contains(UNIT_PATTERN),
        "no number": ~pl.col("line").str.contains(f"[\\d{UNICODE_FRACTIONS}]"),
    })
