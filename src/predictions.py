"""The prediction files of the extraction systems: one frozen JSON file per system, one row per recipe of the
extraction sample, with columns `index`, `ingredients`, `spans` and any extra columns the system adds.

Spans use the common span format: character offsets into the recipe's `ingredients` string (end exclusive), the
TASTEset label and the covered text, plus any fields the system adds (e.g. a score)."""

from pathlib import Path
from typing import TypedDict

import polars as pl

from src import io


class Span(TypedDict):
    """One entity span, as in the gold. Offsets are characters into the text the span belongs to (a recipe's
    `ingredients` string, or one line of it), end exclusive."""

    start: int
    end: int
    label: str  # a TASTEset type, e.g. "FOOD"


class PredictedSpan(Span):
    """A span in a prediction file, with the text it covers. Each system can add its own fields."""

    text: str


def split_lines(ingredients: str) -> list[tuple[int, str]]:
    """The non-empty lines of a recipe's `ingredients` string, each with its offset in the string."""
    lines, offset = [], 0
    for line in ingredients.split("\n"):
        if line.strip():
            lines.append((offset, line))
        offset += len(line) + 1
    return lines


def shift[S: Span](span: S, offset: int) -> S:
    """A copy of span with both offsets moved by offset, e.g. from a line into the whole `ingredients` string."""
    return {**span, "start": span["start"] + offset, "end": span["end"] + offset}


SAMPLE_PATH = io.SAMPLES_DIR / "extraction_sample_seed1_v3.json"
# The systems compared in the evaluation.
SYSTEMS = ["ingredient-parser", "transformer", "qwen3-1shot"]
# Branch experiments: variants of a system, scored only against it, not among the compared systems.
EXPERIMENTS = ["qwen3-1shot-mixed"]
SPAN_FIELDS = {"start": pl.Int64, "end": pl.Int64, "label": pl.String, "text": pl.String}


def path(system: str) -> Path:
    """The prediction file of a system, versioned like the sample it labels."""
    if system not in SYSTEMS + EXPERIMENTS:
        raise ValueError(f"Unknown system {system!r}, expected one of {SYSTEMS + EXPERIMENTS}")
    return io.PREDICTIONS_DIR / f"extraction_{system.replace('-', '_')}_seed1_v3.json"


def span_dtype(**extra_fields: pl.DataType | type[pl.DataType]) -> pl.List:
    """The polars type of a recipe's spans: the common fields followed by the system's extra ones."""
    return pl.List(pl.Struct({**SPAN_FIELDS, **extra_fields}))


def read_sample() -> pl.DataFrame:
    return io.read_frame(SAMPLE_PATH, columns=["index", "ingredients"])


def write(df: pl.DataFrame, system: str) -> None:
    """Checks that every span's text is the text at its offsets, then freezes the file (see io.write_frame)."""
    for index, text, spans in df.select("index", "ingredients", "spans").iter_rows():
        for s in spans:
            if text[s["start"] : s["end"]] != s["text"]:
                raise ValueError(f"Recipe {index}: span {s} does not match the text at its offsets")
    io.write_frame(df, path(system))


def read(system: str) -> dict[int, list[Span]]:
    """Predicted spans per recipe `index`, reduced to offsets and label, as the evaluation needs them."""
    df = io.read_frame(path(system), columns=["index", "spans"])
    return {
        index: [{"start": s["start"], "end": s["end"], "label": s["label"]} for s in spans]
        for index, spans in df.iter_rows()
    }
