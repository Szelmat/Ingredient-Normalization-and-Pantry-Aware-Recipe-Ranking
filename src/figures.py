import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from src import io

TEXT_COLOR = "#1f1f1e"

# Figures are drawn at the thesis text width, so that \includegraphics[width=\textwidth]
# does not rescale them and the font sizes below are the printed sizes.
TEXT_WIDTH_IN = 16 / 2.54

# Cell values use a monospace font, so the digits line up and stay legible at small sizes.
CELL_FONT = ["JetBrains Mono", "DejaVu Sans Mono"]

STYLE = {
    "font.family": "serif",
    # TeX Gyre Termes matches the thesis body font; STIX ships with matplotlib as a Times-like fallback.
    "font.serif": ["TeX Gyre Termes", "STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 100,
    "figure.constrained_layout.use": True,
    "pdf.fonttype": 42,
}

SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "sequential_blue",
    [
        "#f4f8fd",
        "#cde2fb",
        "#9ec5f4",
        "#6da7ec",
        "#3987e5",
        "#256abf",
        "#184f95",
        "#0d366b",
    ],
)

HU_COLUMN_LABELS = {
    "c.": "c.",
    "cup": "cup",
    "tsp.": "tsp.",
    "teaspoon": "teaspoon",
    "oz.": "oz.",
    "lb.": "lb.",
    "g/kg/ml/l": "g/kg/ml/l",
    "gram/milliliter": "gram/milliliter",
    "slash fraction": "törtvonalas tört",
    "mixed number": "vegyes szám",
    "decimal": "tizedes tört",
    "parenthesized package size": "zárójeles kiszerelés",
    "unit": "mértékegység",
    "no unit": "nincs felismert mértékegység",
    "no number": "nincs szám",
}
# Column groups in table order, as (label, number of columns).
HU_COLUMN_GROUPS = [
    ("Amerikai\nűrmérték", 4),
    ("Amerikai\ntömeg", 2),
    ("Metrikus", 2),
    ("Számformák", 4),
    ("Hiányzó\nelemek", 2),
]
HU_ROW_LABELS = {
    "ALL (line-weighted)": "Teljes korpusz (soronként súlyozott)",
    "site mean (unweighted)": "Oldalak átlaga (súlyozatlan)",
}


def apply_style() -> None:
    plt.style.use(STYLE)


def hu_number(value: float, decimals: int = 1) -> str:
    return f"{value:.{decimals}f}".replace(".", ",")


def hu_int(value: int) -> str:
    """Thousands separated by a no-break space, e.g. 1 234 567."""
    return f"{value:,}".replace(",", " ")


def heatmap_rows(table: pl.DataFrame, n: int = 10) -> pl.DataFrame:
    """The corpus-level rows, the n sites with the most recipes, and every other site holding the maximum
    of some column, sites ordered by recipe count. recipe_counts has a "domain" and a "count" column."""
    corpus = table.filter(pl.col("domain").is_in(list(HU_ROW_LABELS)))
    sites = table.filter(~pl.col("domain").is_in(list(HU_ROW_LABELS))).sort(
        "lines", descending=True, nulls_last=True, maintain_order=True
    )
    value_cols = [c for c in sites.columns if c not in ("domain", "lines")]
    extreme = pl.any_horizontal(pl.col(c) == pl.col(c).max() for c in value_cols)
    return pl.concat(
        [
            corpus,
            sites.with_row_index()
            .filter((pl.col("index") < n) | extreme)
            .drop("index"),
        ]
    )


def notation_heatmap(table: pl.DataFrame) -> Figure:
    """Heatmap of a share table (domain rows, percentage columns) with Hungarian labels."""
    value_cols = [c for c in table.columns if c not in ("domain", "lines")]
    values = table.select(value_cols).to_numpy()
    row_labels = table["domain"].replace(HU_ROW_LABELS).to_list()

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 1.6 + 0.24 * len(row_labels)))
    mesh = ax.pcolormesh(
        values,
        cmap=SEQUENTIAL_BLUE,
        vmin=0,
        vmax=values.max(),
        edgecolors="white",
        linewidth=1,
    )
    ax.invert_yaxis()

    for (i, j), v in np.ndenumerate(values):
        ax.text(
            j + 0.5,
            i + 0.5,
            hu_number(v),
            ha="center",
            va="center",
            fontsize=6,
            fontfamily=CELL_FONT,
            # fontweight="semibold",
            color="white" if v > 0.5 * values.max() else TEXT_COLOR,
        )

    ax.set_xticks(
        np.arange(len(value_cols)) + 0.5,
        [HU_COLUMN_LABELS[c] for c in value_cols],
        rotation=45,
        ha="right",
    )
    ax.set_yticks(
        np.arange(len(row_labels)) + 0.5,
        row_labels,
    )
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)

    # Separate the two corpus-level rows from the sites, and label the column groups.
    ax.axhline(2, color=TEXT_COLOR, linewidth=1)
    start = 0
    for name, width in HU_COLUMN_GROUPS:
        ax.text(
            start + width / 2,
            -0.3,
            name,
            ha="center",
            va="bottom",
            fontsize=7,
            fontweight="bold",
        )
        if start:
            ax.axvline(start, color=TEXT_COLOR, linewidth=1)
        start += width

    cbar = fig.colorbar(
        mesh,
        ax=ax,
        shrink=0.6,
        aspect=30,
        pad=0.01,
        format=FuncFormatter(lambda x, _: f"{x:.0f}%"),
    )
    cbar.set_label("A hozzávalósorok aránya")
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=7)
    return fig


def save(fig: Figure, name: str) -> None:
    io.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(io.FIGURES_DIR / f"{name}.pdf")
