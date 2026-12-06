"""Scores predicted entity spans against the gold with nervaluate.

Gold and predictions use the common span format: character offsets into a recipe's `ingredients` string (end
exclusive) with TASTEset labels. Each recipe is one nervaluate document. Only the labels passed in are scored:
spans with any other label are dropped from both sides, so a system is not penalised for labels it cannot produce.

FOOD can be matched leniently. Systems differ in how much of the noun phrase they put in the food's name
(ingredient-parser: `brown sugar`; TASTEset: `brown` COLOR + `sugar` FOOD), so a predicted FOOD span counts as
the gold FOOD span it contains, provided it
- contains exactly one gold FOOD span and overlaps no other one, and
- overlaps no gold span of another scored label, since it must not take over text the gold labels as e.g. UNIT.
Such a prediction is snapped to the gold span's offsets before scoring. Only words outside the scored labels
(unlabeled text, or labels that are not scored) can make it longer than the gold span."""

import dataclasses
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from nervaluate import Evaluator

from src import io, predictions
from src.predictions import Span, split_lines

GOLD_PATH = io.DATA_DIR / "annotations" / "extraction_gold_seed1_v4.json"
SCHEMES = ["strict", "exact", "partial", "ent_type"]

# The labels ingredient-parser can produce: QTY, UNIT, PREP, PURPOSE and the name tokens. PHYSICAL_QUALITY only
# comes from SIZE and NAME_MOD, so it is scored in a separate set.
CORE_LABELS = ["QUANTITY", "UNIT", "PROCESS", "PURPOSE", "FOOD"]
LABEL_SETS = {
    "core": CORE_LABELS,
    "core + PHYSICAL_QUALITY": [*CORE_LABELS, "PHYSICAL_QUALITY"],
}


def load_gold(path: Path = GOLD_PATH) -> dict[int, list[Span]]:
    """Gold spans per recipe `index`, from the Label Studio JSON export, after verifying its hash.
    Relations are ignored; a span with several labels gives one span per label."""
    io.verify(path)
    gold = {}
    for task in json.loads(path.read_text(encoding="utf-8")):
        (annotation,) = task["annotations"]
        gold[task["data"]["index"]] = [
            {"start": r["value"]["start"], "end": r["value"]["end"], "label": label}
            for r in annotation["result"]
            if r["type"] == "labels"
            for label in r["value"]["labels"]
        ]
    return gold


def _overlaps(a: Span, b: Span) -> bool:
    return a["start"] < b["end"] and b["start"] < a["end"]


def relax_food(
    gold: list[Span], pred: list[Span], labels: list[str]
) -> tuple[list[Span], int]:
    """Returns the predictions of one recipe with each FOOD span that meets the lenient rule (module docstring)
    snapped to the gold FOOD span it contains, and the number of spans that were snapped (changed offsets)."""
    gold_food = [g for g in gold if g["label"] == "FOOD"]
    gold_other = [g for g in gold if g["label"] != "FOOD" and g["label"] in labels]
    relaxed, snapped = [], 0
    for p in pred:
        if p["label"] == "FOOD":
            overlapping = [g for g in gold_food if _overlaps(p, g)]
            if (
                # Only 1 gold FOOD span is overlapping, the whole of the gold FOOD entity is inside the span and it doesn't collide with entities in other valid labels with gold
                len(overlapping) == 1
                and p["start"] <= overlapping[0]["start"]
                and overlapping[0]["end"] <= p["end"]
                and not any(_overlaps(p, g) for g in gold_other)
            ):
                target = overlapping[0]
                snapped += (p["start"], p["end"]) != (target["start"], target["end"])
                p = {**p, "start": target["start"], "end": target["end"]}
        relaxed.append(p)
    return relaxed, snapped


def restrict(spans: dict, labels: list[str]) -> dict[object, list[Span]]:
    """The spans of each document that have one of the given labels, documents in sorted order."""
    return {
        doc: [s for s in spans[doc] if s["label"] in labels] for doc in sorted(spans)
    }


def prepare_predictions(
    gold: dict, pred: dict, labels: list[str], lenient_food: bool = True
) -> tuple[dict[object, list[Span]], int]:
    """The predictions restricted to the given labels, with the lenient FOOD rule applied, and the number of FOOD
    spans it snapped. With restrict(gold, labels), this is what every score here is computed on."""
    if set(gold) != set(pred):
        raise ValueError(
            f"Gold and predictions cover different documents: {set(gold) ^ set(pred)}"
        )
    gold, pred = restrict(gold, labels), restrict(pred, labels)
    if not lenient_food:
        return pred, 0
    snapped = 0
    for doc in pred:
        pred[doc], n = relax_food(gold[doc], pred[doc], labels)
        snapped += n
    return pred, snapped


def evaluate(
    gold: dict, pred: dict, labels: list[str], lenient_food: bool = True
) -> tuple[pl.DataFrame, int]:
    """Scores pred against gold on the given labels, per label and overall, under every nervaluate scheme.
    Returns the scores, one row per (scheme, label), and the number of FOOD spans the lenient rule snapped."""
    pred, snapped = prepare_predictions(gold, pred, labels, lenient_food)
    gold = restrict(gold, labels)
    # nervaluate's span ends are inclusive.
    true_docs = [[{**s, "end": s["end"] - 1} for s in gold[doc]] for doc in gold]
    pred_docs = [[{**s, "end": s["end"] - 1} for s in pred[doc]] for doc in gold]

    results = Evaluator(true_docs, pred_docs, tags=labels, loader="dict").evaluate()
    rows = []
    for scheme in SCHEMES:
        scored = [("overall", results["overall"][scheme])]
        scored += [
            (label, results["entities"][label][scheme])
            for label in labels
            if label in results["entities"]
        ]
        rows += [
            {"scheme": scheme, "label": label, **dataclasses.asdict(r)}
            for label, r in scored
        ]
    return pl.DataFrame(rows), snapped


def evaluate_systems(lenient_food: bool = True) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Scores of every system with a prediction file for every label set in LABEL_SETS, with `system` and
    `label set` columns, and per system and label set the number of FOOD spans the lenient rule snapped.
    A system whose prediction file does not exist yet (e.g. a model not trained yet) is skipped."""
    gold = load_gold()
    frames, snapped = [], []
    for system in predictions.SYSTEMS:
        if not predictions.path(system).exists():
            print(f"{system}: no predictions yet ({predictions.path(system).name})")
            continue
        pred = predictions.read(system)
        for name, labels in LABEL_SETS.items():
            scores, n = evaluate(gold, pred, labels, lenient_food=lenient_food)
            frames.append(
                scores.select(
                    pl.lit(system).alias("system"),
                    pl.lit(name).alias("label set"),
                    pl.all(),
                )
            )
            snapped.append(
                {"system": system, "label set": name, "snapped FOOD spans": n}
            )
    return pl.concat(frames), pl.DataFrame(snapped)


def exact_matches(gold: dict, pred: dict) -> set[tuple]:
    """The gold spans a prediction matches exactly, label and offsets, as (doc, start, end, label). With the
    output of restrict() and prepare_predictions(), these are the spans nervaluate's strict scheme counts as
    correct."""

    def keys(spans: dict) -> set[tuple]:
        return {
            (doc, s["start"], s["end"], s["label"]) for doc in spans for s in spans[doc]
        }

    return keys(gold) & keys(pred)


def document_counts(
    gold: dict, pred: dict, labels: list[str], lenient_food: bool = True
) -> pl.DataFrame:
    """Per document and label: exact matches, predicted spans and gold spans, the counts strict F1 is made of
    (F1 = 2 * correct / (predicted + gold)). For resampling documents in bootstrap_f1."""
    pred, _ = prepare_predictions(gold, pred, labels, lenient_food)
    gold = restrict(gold, labels)
    correct = Counter((doc, label) for doc, _, _, label in exact_matches(gold, pred))
    return pl.DataFrame(
        [
            {
                "doc": str(doc),
                "label": label,
                "correct": correct[doc, label],
                "predicted": sum(s["label"] == label for s in pred[doc]),
                "gold": sum(s["label"] == label for s in gold[doc]),
            }
            for doc in gold
            for label in labels
        ]
    )


COUNTS = ["correct", "predicted", "gold"]


def _strict_f1(totals: np.ndarray) -> np.ndarray:
    """Strict F1 per label, then overall (micro-averaged), from COUNTS summed over documents: ... x labels x COUNTS."""
    totals = np.concatenate(
        [totals, totals.sum(-2, keepdims=True)], -2
    )  # the overall counts, as one more label
    correct, predicted, gold = np.moveaxis(totals, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(predicted + gold > 0, 2 * correct / (predicted + gold), 0.0)


def bootstrap_f1(
    counts: dict[str, pl.DataFrame],
    reference: str,
    n: int = 2000,
    seed: int = 1,
    level: float = 0.95,
) -> pl.DataFrame:
    """Paired bootstrap over documents: every system is scored on the same resampled documents. Returns per label
    (and "overall", micro-averaged) and system the strict F1, its confidence interval, and the difference to the
    reference system with its interval. A difference interval that excludes 0 means the gap is unlikely to be
    an accident of which documents were sampled."""
    labels = counts[reference]["label"].unique(maintain_order=True).to_list()
    docs = counts[reference]["doc"].unique(maintain_order=True).to_list()
    arrays = {}  # per system: documents x labels x COUNTS
    for system, df in counts.items():
        wide = df.pivot(on="label", index="doc", values=COUNTS)
        assert wide["doc"].to_list() == docs, (
            f"{system} covers different documents than {reference}"
        )
        arrays[system] = np.stack(
            [
                wide.select(f"{c}_{label}" for label in labels).to_numpy()
                for c in COUNTS
            ],
            -1,
        )

    samples = np.random.default_rng(seed).integers(0, len(docs), size=(n, len(docs)))
    point = {s: _strict_f1(a.sum(0)) for s, a in arrays.items()}  # labels + 1
    boot = {
        s: _strict_f1(a[samples].sum(1)) for s, a in arrays.items()
    }  # n x (labels + 1)
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    rows = []
    for system in counts:
        diff = boot[system] - boot[reference]
        for j, label in enumerate(labels + ["overall"]):
            rows.append(
                {
                    "label": label,
                    "system": system,
                    "f1": point[system][j],
                    "f1 low": np.percentile(boot[system][:, j], lo),
                    "f1 high": np.percentile(boot[system][:, j], hi),
                    f"diff to {reference}": point[system][j] - point[reference][j],
                    "diff low": np.percentile(diff[:, j], lo),
                    "diff high": np.percentile(diff[:, j], hi),
                }
            )
    return pl.DataFrame(rows)


def by_line(
    spans: dict[int, list[Span]], texts: dict[int, str]
) -> dict[tuple[int, int], list[Span]]:
    """Splits per-recipe spans into per-line documents keyed by (index, n), the recipe's nth non-empty line, with
    offsets into the recipe text kept, so line-level subsets can be scored with the same functions."""
    return {
        (index, n): [
            s for s in spans[index] if offset <= s["start"] < offset + len(line)
        ]
        for index, text in texts.items()
        for n, (offset, line) in enumerate(split_lines(text))
    }
