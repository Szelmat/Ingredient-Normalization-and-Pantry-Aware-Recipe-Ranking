import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib import font_manager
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
    "axes.titlesize": 9,
    "axes.titlelocation": "left",
    # Open axes with light horizontal grid lines behind the data; the heatmap turns these off.
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": "#e5e5e3",
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "legend.fontsize": 8,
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
    "no unit": "nincs felismert mértékegység",
    "no number": "nincs szám",
}
# Cleaning rules, for the cleaning table.
HU_FIX_LABELS = {
    "&frac remnant": "&frac-maradvány",
    "named HTML entity": "nevesített HTML-entitás",
    "numeric HTML entity": "numerikus HTML-entitás",
    "HTML tag": "HTML-címke",
    "backslash fraction": "fordított perjeles tört",
    "glued mixed number": "egybeírt vegyes szám",
    "repeated whitespace": "ismétlődő szóköz",
    "line-start fraction code": "sor eleji törtkód",
    "fraction code range": "törtkód-tartomány",
    "mixed number without slash": "törtvonal nélküli vegyes szám",
    "line-start collapsed mixed number": "sor eleji összevont vegyes szám",
    "alternative after or": "„or” utáni törtkód",
    "fraction code candidate": "törtkódgyanús sor",
    "leading/trailing whitespace": "szóköz a sor elején/végén",
    "empty line": "üres sor",
    "None placeholder": "„None” helykitöltő",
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


def _register_tex_gyre() -> None:
    """TeX Gyre Termes ships with TeX Live, outside the system font paths, so matplotlib does not find it on its own."""
    kpsewhich = shutil.which("kpsewhich")
    if kpsewhich is None:
        return
    regular = subprocess.run(
        [kpsewhich, "texgyretermes-regular.otf"], capture_output=True, text=True
    ).stdout.strip()
    if regular:
        for path in Path(regular).parent.glob("texgyretermes-*.otf"):
            font_manager.fontManager.addfont(path)


def apply_style() -> None:
    _register_tex_gyre()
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
    ax.grid(False)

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


KEPT_COLOR = "#6da7ec"
REMOVED_COLOR = "#184f95"


def _score_histogram(
    ax, scores: pl.Series, threshold: float, title: str, ylabel: str
) -> None:
    # No match scores below the lowest tenth present, so the axis starts there.
    low = np.floor(scores.to_numpy().min() * 10) / 10
    bins = np.linspace(0, 1, 41)
    counts, edges = np.histogram(scores.to_numpy(), bins=bins)
    colors = [REMOVED_COLOR if left >= threshold else KEPT_COLOR for left in edges[:-1]]
    ax.bar(
        edges[:-1],
        counts,
        width=np.diff(edges),
        align="edge",
        color=colors,
        edgecolor="white",
        linewidth=0.6,
    )
    ax.axvline(threshold, color=TEXT_COLOR, linewidth=0.8, linestyle="--")
    ax.text(
        threshold,
        0.97,
        f"küszöb ({hu_number(threshold)}) ",
        transform=ax.get_xaxis_transform(),
        ha="right",
        va="top",
        fontsize=7,
    )
    if title != "":
        ax.set_title(title)
    ax.set_xlabel("A legjobb egyezés pontszáma")
    ax.set_ylabel(ylabel)
    ax.set_xlim(low, 1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: hu_number(x)))


def tasteset_overlap(
    corpus_best: pl.Series, threshold: float, corpus_size: int
) -> Figure:
    """Best TASTEset match score per corpus candidate recipe, before the copies are removed from the corpus.
    corpus_size is the number of recipes left in the corpus, candidates or not."""
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.6))
    _score_histogram(ax, corpus_best, threshold, "", "Korpuszreceptek")
    removed = int((corpus_best >= threshold).sum())
    ax.text(
        threshold + 0.01,
        0.6,
        f"törölve a korpuszból:\n{hu_int(removed)} recept",
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="top",
        fontsize=7,
        color=TEXT_COLOR,
    )
    ax.text(
        0.03,
        0.6,
        f"megtartott jelöltek: {hu_int(len(corpus_best) - removed)}\n"
        f"(a korpuszban összesen\n{hu_int(corpus_size)} recept marad)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        color=TEXT_COLOR,
    )
    return fig


# Three steps of the thesis blue (SEQUENTIAL_BLUE), light to dark, so they also separate in grayscale print;
# F1, the headline score, is the darkest.
METRIC_COLORS = {"precision": "#9ec5f4", "recall": "#3987e5", "f1": "#184f95"}
HU_METRIC_LABELS = {"precision": "Pontosság", "recall": "Felidézés", "f1": "F1"}


def _label_positions(labels: list[str]) -> tuple[np.ndarray, int]:
    """Group positions on the x axis, with a gap before the labels starting with "overall", and the number of
    per-label groups before the gap."""
    n_detail = sum(1 for label in labels if not label.startswith("overall"))
    return np.array(
        [i if i < n_detail else i + 0.6 for i in range(len(labels))]
    ), n_detail


def _score_axes(
    ax,
    labels: list[str],
    x: np.ndarray,
    n_detail: int,
    ylabel: str,
    ncol: int,
    gold_counts: dict[str, int],
) -> None:
    """The shared look of the extraction score figures: label ticks with the number of gold spans under each, a
    divider before the overall scores, a 0-1 score axis and the legend above the plot."""
    # PHYSICAL_QUALITY is wrapped, else it runs into its neighbour's label (FOOD) at this width.
    tick_labels = [
        {
            "PHYSICAL_QUALITY": "PHYSICAL_\nQUALITY",
            "overall": "összesen",
            "overall + PHYSICAL_QUALITY": "összesen\n+ PHYSICAL_\nQUALITY",
        }.get(label, label)
        + f"\n($n$ = {hu_int(gold_counts[label])})"  # italic n, as LaTeX sets $n$ in the text
        for label in labels
    ]
    # Multi-line labels centered line by line, so each stays under its own group.
    ax.set_xticks(x, tick_labels, fontsize=7, multialignment="center")
    ax.axvline((x[n_detail - 1] + x[n_detail]) / 2, color="#c9c9c6", linewidth=0.6)
    ax.set_ylim(0, 1.08)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: hu_number(y)))
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=ncol)


def extraction_scores(strict: pl.DataFrame, gold_counts: dict[str, int]) -> Figure:
    """Strict precision, recall and F1 of one system, per label and overall, with the F1 bootstrap confidence
    interval as a whisker (the bootstrap only gives intervals for F1). strict has the columns label, precision,
    recall, f1, f1 low and f1 high, one row per label in plotting order; labels starting with "overall" are drawn
    after a gap, as the summary rows. gold_counts is the number of gold spans of each label, shown under it."""
    labels = strict["label"].to_list()
    x, n_detail = _label_positions(labels)
    width = 0.26

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.8))
    for offset, (metric, color) in zip((-width, 0, width), METRIC_COLORS.items()):
        values = strict[metric].to_numpy()
        ax.bar(
            x + offset,
            values,
            width=width - 0.03,
            color=color,
            label=HU_METRIC_LABELS[metric],
        )
        if metric == "f1":
            low, high = strict["f1 low"].to_numpy(), strict["f1 high"].to_numpy()
            ax.errorbar(
                x + offset,
                values,
                yerr=[values - low, high - values],
                fmt="none",
                ecolor=TEXT_COLOR,
                elinewidth=0.6,
                capsize=1.5,
                capthick=0.6,
            )
            for xi, value, top in zip(x + offset, values, high):
                ax.text(
                    xi,
                    top + 0.015,
                    hu_number(value, 3),
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    color=TEXT_COLOR,
                )
    _score_axes(
        ax, labels, x, n_detail, "Pontszám (szigorú)", ncol=3, gold_counts=gold_counts
    )
    return fig


# The baseline light, the fine-tuned model dark, the LLM between them; each system keeps its color in every figure.
SYSTEM_COLORS = {
    "ingredient-parser": "#9ec5f4",
    "qwen3-1shot": "#3987e5",
    "transformer": "#184f95",
}
HU_SYSTEM_LABELS = {
    "ingredient-parser": "ingredient-parser (alapvonal)",
    "qwen3-1shot": "Qwen3-8B (egy példa)",
    "transformer": "finomhangolt MiniLM",
}


def system_comparison(
    f1: pl.DataFrame, systems: list[str], gold_counts: dict[str, int]
) -> Figure:
    """Strict F1 of the systems side by side, in the given order, per label and overall, with its bootstrap
    confidence interval as a whisker. f1 has the columns label, system, f1, f1 low and f1 high, the labels in
    plotting order; labels starting with "overall" are drawn after a gap. gold_counts is the number of gold spans
    of each label, shown under it."""
    labels = f1["label"].unique(maintain_order=True).to_list()
    x, n_detail = _label_positions(labels)
    width = 0.76 / len(systems)
    offsets = (np.arange(len(systems)) - (len(systems) - 1) / 2) * width
    # Value labels are smaller when three bars share a group, so they do not run into each other.
    label_size = 6 if len(systems) <= 2 else 5

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.8))
    for offset, system in zip(offsets, systems):
        color = SYSTEM_COLORS[system]
        rows = pl.DataFrame({"label": labels}).join(
            f1.filter(pl.col("system") == system), on="label", how="left"
        )
        values = rows["f1"].to_numpy()
        ax.bar(
            x + offset,
            values,
            width=width - 0.03,
            color=color,
            label=HU_SYSTEM_LABELS[system],
        )
        ax.errorbar(
            x + offset,
            values,
            yerr=[
                values - rows["f1 low"].to_numpy(),
                rows["f1 high"].to_numpy() - values,
            ],
            fmt="none",
            ecolor=TEXT_COLOR,
            elinewidth=0.6,
            capsize=1.5,
            capthick=0.6,
        )
        for xi, value, high in zip(x + offset, values, rows["f1 high"].to_numpy()):
            ax.text(
                xi,
                high + 0.015,
                hu_number(value, 3),
                ha="center",
                va="bottom",
                fontsize=label_size,
                color=TEXT_COLOR,
            )
    _score_axes(
        ax,
        labels,
        x,
        n_detail,
        "F1 (szigorú)",
        ncol=len(systems),
        gold_counts=gold_counts,
    )
    return fig


def save(fig: Figure, name: str) -> None:
    io.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(io.FIGURES_DIR / f"{name}.pdf")
