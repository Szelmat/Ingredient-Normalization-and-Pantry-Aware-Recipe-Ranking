"""TASTEset with the documented label corrections applied, see data/annotations/tasteset_corrections.json.
The raw file stays untouched, so every change can be traced and undone. Apply them before any train/test split."""

import ast
import json
from pathlib import Path

import polars as pl

from src import io

TASTESET_PATH = io.RAW_DIR / "tasteset" / "TASTEset.csv"
CORRECTIONS_PATH = io.DATA_DIR / "annotations" / "tasteset_corrections.json"


def _to_entity(text: str, item: dict, recipe: int) -> dict:
    """Builds an entity in TASTEset's format, after checking that its spans point at the expected text."""
    actual = " ".join(text[start:end] for start, end in item["spans"])
    if actual != item["text"]:
        raise ValueError(f"Recipe {recipe}: spans {item['spans']} contain {actual!r}, expected {item['text']!r}")
    span = "[" + "".join(f"({start}, {end}), " for start, end in item["spans"]) + "]"
    return {"span": span, "type": item["type"], "entity": item["text"]}


def apply_corrections(df: pl.DataFrame, corrections: list[dict]) -> pl.DataFrame:
    """Returns df with the corrections applied; recipes without a correction stay byte-identical.
    Raises ValueError if a correction doesn't match the data, instead of silently skipping it."""
    texts = df["ingredients"].to_list()
    encoded = df["ingredients_entities"].to_list()
    entities = {}

    for correction in corrections:
        recipe = correction["recipe"]
        text = texts[recipe]
        if correction["line"] not in text.split("\n"):
            raise ValueError(f"Recipe {recipe} has no line {correction['line']!r}")
        current = entities.setdefault(recipe, json.loads(encoded[recipe]))
        for item in correction["remove"]:
            entity = _to_entity(text, item, recipe)
            if entity not in current:
                raise ValueError(f"Recipe {recipe} has no entity {entity}")
            current.remove(entity)
        current.extend(_to_entity(text, item, recipe) for item in correction["add"])

    for recipe, current in entities.items():
        current.sort(key=lambda entity: ast.literal_eval(entity["span"])[0])
        encoded[recipe] = json.dumps(current, ensure_ascii=False)
    return df.with_columns(pl.Series("ingredients_entities", encoded))


def load_corrected(path: Path = TASTESET_PATH, corrections_path: Path = CORRECTIONS_PATH) -> pl.DataFrame:
    """Loads the frozen TASTEset file, after verifying its hash, with the corrections applied."""
    corrections = json.loads(corrections_path.read_text(encoding="utf-8"))["corrections"]
    return apply_corrections(io.read_frame(path), corrections)
