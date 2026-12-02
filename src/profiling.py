from difflib import SequenceMatcher
from pathlib import Path

import polars as pl

from src import io
from src.cleaning import AMOUNT_START, CANDIDATE_UNITS, COOKING_CODES, split_ingredients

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

# What each heatmap column counts, for the thesis; matching is case-insensitive throughout.
NOTATION_DEFINITIONS = {
    "c.": "„c” vagy „c.” közvetlenül szám vagy záró zárójel után (köztük szóköz lehet), utána szóköz vagy sor vége",
    "cup": "„cup” vagy „cups” önálló szóként",
    "tsp.": "„tsp” vagy „tsps” önálló szóként, ponttal vagy anélkül",
    "teaspoon": "„teaspoon” vagy „teaspoons” önálló szóként",
    "oz.": "„oz”, „ounce” vagy „ounces” önálló szóként",
    "lb.": "„lb”, „lbs”, „pound” vagy „pounds” önálló szóként",
    "g/kg/ml/l": "szám (egész vagy tizedes), legfeljebb egy szóköz, majd „g”, „kg”, „ml” vagy „l” önálló szóként",
    "gram/milliliter": "„gram”, „kilogram”, „milliliter” vagy „millilitre” kiírva, egyes vagy többes számban",
    "slash fraction": "bármely számjegysorozat–perjel–számjegysorozat",
    "mixed number": "egész szám, szóköz vagy kötőjel, majd törtvonalas tört („1 1/2”, „1-1/2”)",
    "decimal": "pont, utána legalább egy számjegy, előtte nulla vagy több számjegy („0.5”, „.5”)",
    "parenthesized package size": "szám, majd zárójelben szám és súly- vagy űrtartalom-egység („1 (16 oz.) can”)",
    "no unit": "a sor egyetlen ismert mértékegységet sem tartalmaz önálló szóként, egyes vagy többes számban: "
    "cup, tablespoon (tbsp, tbl), teaspoon (tsp), ounce (oz), pound (lb), pint (pt), quart (qt), gallon (gal), "
    "gram, kilogram (kg), milligram (mg), liter vagy litre, milliliter (ml), deciliter (dl), centiliter (cl), "
    "pinch, dash; a „c”, „t”, „g” és „l” betűt csak szám vagy záró zárójel után; "
    "a tároló- és darabszavak (pl. can, package, clove, stick) nem számítanak mértékegységnek",
    "no number": "a sorban nincs arab számjegy és Unicode-tört sem",
}

UNIT_PATTERN = (
    r"(?i)\b(?:cups?|tablespoons?|tbsps?|tbls?|teaspoons?|tsps?|ounces?|oz|pounds?|lbs?|pints?|pts?|quarts?|qts?"
    r"|gallons?|gals?|(?:kilo|milli)?grams?|kg|mg|(?:milli|deci|centi)?lit(?:er|re)s?|ml|dl|cl|pinch(?:es)?|dash(?:es)?)\b"
    # Single-letter abbreviations only right after a number, e.g. "1 c. sugar", "2 T butter", "500g flour".
    r"|[\d)]\s*(?:c|t|g|l)\b"
)

# "1 1/2 cups" scraped as "112 cups"
COLLAPSED_MIXED_PATTERN = rf"(?i){AMOUNT_START}([1-9](?:{'|'.join(COOKING_CODES)}))\s*(?:{CANDIDATE_UNITS})(?:[^a-z]|$)"
# Any three-digit amount before the same units, the baseline for the pattern above.
THREE_DIGIT_UNIT_PATTERN = rf"(?i){AMOUNT_START}(\d{{3}})\s*(?:{CANDIDATE_UNITS})(?:[^a-z]|$)"
# Share of 100-999 that is a digit plus a cooking code, i.e. what to expect by chance.
CODE_SHARE_OF_THREE_DIGIT = 9 * len(COOKING_CODES) / 900


def write_definition_latex_table(
    path: Path = io.TABLES_DIR / "notation_definitions.tex",
    labels: dict[str, str] | None = None,
) -> None:
    """Write NOTATION_DEFINITIONS as a LaTeX table, one row per heatmap column; labels renames the columns."""
    labels = labels or {}
    df = pl.DataFrame(
        {
            "oszlop": [labels.get(k, k) for k in NOTATION_DEFINITIONS],
            "definíció": list(NOTATION_DEFINITIONS.values()),
        }
    )
    io.write_tex_table(
        df,
        path,
        align=r"l>{\raggedright\arraybackslash}p{0.7\textwidth}",
        caption="A hőtérkép oszlopainak definíciója",
        label="tab:notation_definitions",
        note="A kis- és nagybetűket nem különböztetjük meg. Az oszlopok nem zárják ki egymást: egy sor több "
        "oszlopba is beleszámíthat, és minden vegyes szám a törtvonalas törtek közé is beszámít.",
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
            "source",
            split_ingredients(pl.col("ingredients")).alias("line"),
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


def score_candidates(
    query: pl.DataFrame, corpus: pl.DataFrame, n_candidates: int = 10
) -> pl.DataFrame:
    """Scores the corpus recipes sharing the most lines with each query recipe (ties: closest length, then index).
    The score is the lower of the two line coverages, so a long recipe can't match on generic lines like "2 eggs"."""
    # Every (query recipe, corpus recipe) pair with an identical line, and how many lines they share.
    shared = query.join(corpus, on="line").group_by("query_id", "index").len("shared")

    # Ties are broken by how close the two recipes are in length.
    query_sizes = query.group_by("query_id").len("query_lines")
    corpus_sizes = corpus.group_by("index").len("corpus_lines")
    size_gap = (pl.col("corpus_lines") - pl.col("query_lines")).abs()

    # The n_candidates corpus recipes sharing the most lines with each query recipe.
    candidates = (
        shared.join(query_sizes, on="query_id")
        .join(corpus_sizes, on="index")
        .sort(
            pl.col("query_id"), pl.col("shared"), size_gap, pl.col("index"),
            descending=[False, True, False, False],
        )
        .group_by("query_id", maintain_order=True)
        .head(n_candidates)
        .select("query_id", "index", "shared")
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
    return scored.with_columns(
        pl.min_horizontal("query_cov", "corpus_cov").alias("score")
    )


def recipe_collisions(
    query: pl.DataFrame, corpus: pl.DataFrame, n_candidates: int = 10
) -> pl.DataFrame:
    """The best scoring corpus recipe for every query recipe."""
    return (
        score_candidates(query, corpus, n_candidates)
        .sort("score", "shared", descending=True)
        .group_by("query_id", maintain_order=True)
        .first()
        .sort("query_id")
    )


def tasteset_line_sets(tasteset: pl.DataFrame) -> pl.DataFrame:
    """Adds an index to each TASTEset row, referencing the recipe it came from"""
    return recipe_line_sets(
        tasteset.with_row_index("query_id"),
        "query_id",
        split_ingredients(pl.col("ingredients")),
    )


def corpus_line_sets(df: pl.DataFrame) -> pl.DataFrame:
    """Turn the corpus into one row per ingredient line"""
    return recipe_line_sets(df, "index", split_ingredients(pl.col("ingredients")))


def tasteset_candidates(df: pl.DataFrame, tasteset: pl.DataFrame) -> pl.DataFrame:
    """The scored corpus candidates of every TASTEset recipe; query_id is the TASTEset row."""
    return score_candidates(tasteset_line_sets(tasteset), corpus_line_sets(df)).select(
        "query_id", "index", "shared", "score"
    )


def tasteset_copies(df: pl.DataFrame, candidates: pl.DataFrame) -> pl.DataFrame:
    """The rows of df among the candidates that copy a TASTEset recipe, with query_id and score of their best match."""
    best = (
        candidates.filter(pl.col("score") >= COLLISION_THRESHOLD)
        .sort("score", descending=True)
        .group_by("index", maintain_order=True)
        .first()
        .select("index", "query_id", "score")
    )
    return df.join(best, on="index").sort("index")


def best_tasteset_matches(df: pl.DataFrame, tasteset: pl.DataFrame) -> pl.DataFrame:
    """The best TASTEset match of every recipe in df that shares a line with TASTEset, with every TASTEset
    recipe sharing a line scored, not only the top candidates. Meant for small frames like the samples."""
    query = corpus_line_sets(df).rename({"index": "query_id"})
    reference = tasteset_line_sets(tasteset).rename({"query_id": "index"})
    return recipe_collisions(query, reference, n_candidates=tasteset.height).select(
        pl.col("query_id").alias("index"),
        pl.col("index").alias("tasteset_id"),
        "shared",
        "score",
    )
