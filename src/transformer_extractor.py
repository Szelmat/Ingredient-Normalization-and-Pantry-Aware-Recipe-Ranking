"""Transformer token classifier for ingredient entities, fine-tuned on TASTEset, with its output in the common span
format: character offsets into the recipe's `ingredients` string, with TASTEset labels. The pretrained encoder is
one of BASE_MODELS, chosen by cross-validation (scripts/train_transformer.py).

The model works per ingredient line and labels words with BIO tags (B-FOOD, I-FOOD, ..., O). A word is what the
tokenizer's pre-tokenizer splits off (whitespace and punctuation), and only a word's first subword counts, as in
the standard Hugging Face token classification recipe: in training only the first subword carries a label
(`encode_labels`), and at inference a word takes its first subword's label (the pipeline's
`aggregation_strategy="first"`). Spans therefore always cover whole words. At inference, a word also ends where
digits meet letters (`split_digits`), so a unit written without a space ("1/2oz", "200g") is a word of its own.

Everything except `load_pipeline` is plain Python, so it can be tested without torch."""

import ast
import json
import random
from collections.abc import Sequence
from typing import TypedDict

import polars as pl

from src import io
from src.extraction_eval import CORE_LABELS
from src.predictions import PredictedSpan, Span, shift, split_lines

# The candidate pretrained encoders, by short name: the Hugging Face Hub id and commit, so that every run starts
# from the same weights. Both are uncased (they lowercase their input), so the comparison is not confounded by
# casing, and the corpus's capitalisation (more capitalised line starts than TASTEset) does not matter; the spans
# still point into the original text. Both use WordPiece tokenizers, which load_pipeline needs.
BASE_MODELS = {
    "distilbert": ("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be"),  # 66M parameters
    "minilm": ("microsoft/MiniLM-L12-H384-uncased", "44acabbec0ef496f6dbc93adadea57f376b7c0ec"),  # 33M parameters
}
SEED = 1
N_FOLDS = 5  # cross-validation folds on TASTEset, for choosing the base model, training data and epochs
MODEL_DIR = io.ROOT_DIR / "models" / f"transformer_tasteset_seed{SEED}"

TYPES = [
    "FOOD", "QUANTITY", "UNIT", "PROCESS", "PHYSICAL_QUALITY", "COLOR", "TRADE_NAME", "TASTE", "PURPOSE",
    "EXAMPLE", "DIET", "PART", "POSSIBLE_SUBSTITUTE", "EXCLUDED", "EXCLUSIVE",
]
LABELS = ["O"] + [f"{prefix}-{t}" for t in TYPES for prefix in ("B", "I")]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
IGNORE = -100  # label id the loss skips: special tokens and non-first subwords


class Example(TypedDict):
    """One TASTEset ingredient line with its spans (offsets into the line)."""

    id: tuple  # (recipe, line number), plus "abbreviated" for an abbreviated copy
    text: str
    spans: list[Span]


class ScoredSpan(PredictedSpan):
    score: float  # the mean probability of the span's words' predicted labels


# --- Data -------------------------------------------------------------------------------------------------------

def tasteset_lines(tasteset: pl.DataFrame, recipes: list[int]) -> list[Example]:
    """One example per ingredient line of the given TASTEset recipes (row numbers of `tasteset.load_corrected()`),
    with span offsets into the line. A discontinuous entity (several spans) becomes one span per fragment, all with
    its type."""
    examples: list[Example] = []
    for recipe in recipes:
        row = tasteset.row(recipe, named=True)
        spans: list[Span] = [
            {"start": start, "end": end, "label": e["type"]}
            for e in json.loads(row["ingredients_entities"])
            for start, end in ast.literal_eval(e["span"])
        ]
        for n, (offset, line) in enumerate(split_lines(row["ingredients"])):
            in_line = [shift(s, -offset) for s in spans if offset <= s["start"] and s["end"] <= offset + len(line)]
            examples.append({"id": (recipe, n), "text": line, "spans": sorted(in_line, key=lambda s: s["start"])})
    return examples


# Abbreviations of the units TASTEset writes out in full, from the corpus notation patterns in src/profiling.py
# (UNIT_PATTERN). Plural full forms map to the same abbreviations ("cups" -> "c.").
ABBREVIATIONS = {
    "cup": ["c.", "c", "C."],
    "teaspoon": ["tsp.", "tsp", "t.", "t"],
    "tablespoon": ["Tbsp.", "tbsp.", "tbsp", "T.", "T", "tbl."],
    "ounce": ["oz.", "oz"],
    "pound": ["lb.", "lb", "lbs.", "lbs"],
    "pint": ["pt.", "pt"],
    "quart": ["qt.", "qt"],
    "gallon": ["gal.", "gal"],
    "gram": ["g"],
    "kilogram": ["kg"],
    "milliliter": ["ml"],
    "millilitre": ["ml"],
    "liter": ["l"],
    "litre": ["l"],
}


def _full_unit(text: str) -> str | None:
    """The ABBREVIATIONS key a UNIT span's text is the full form of, singular or plural, or None."""
    word = text.lower()
    if word in ABBREVIATIONS:
        return word
    return word[:-1] if word.endswith("s") and word[:-1] in ABBREVIATIONS else None


def abbreviate_units(example: Example, rng: random.Random) -> Example | None:
    """A copy of a TASTEset line with every UNIT span written in full replaced by a randomly chosen abbreviation
    ("2 cups flour" -> "2 c. flour"), the other spans shifted to the new offsets. The abbreviation, period included,
    is the new UNIT span, as in the gold. None if the line has no such unit, or a span overlaps one."""
    text, spans = example["text"], example["spans"]
    # (start, end) of each UNIT span written in full -> its abbreviation, drawn in span order.
    replaced = {
        (s["start"], s["end"]): rng.choice(ABBREVIATIONS[full])
        for s in spans
        if s["label"] == "UNIT" and (full := _full_unit(text[s["start"] : s["end"]]))
    }
    partly_overlapping = any(
        s["start"] < end and start < s["end"] and (s["start"], s["end"]) != (start, end)
        for s in spans for start, end in replaced
    )
    if not replaced or partly_overlapping:
        return None

    def moved(offset: int) -> int:
        """Where an offset outside the replaced spans ends up in the new line."""
        return offset + sum(len(new) - (end - start) for (start, end), new in replaced.items() if end <= offset)

    new_text, position = "", 0
    for (start, end), new in replaced.items():
        new_text += text[position:start] + new
        position = end
    new_spans: list[Span] = []
    for s in spans:
        start = moved(s["start"])
        new = replaced.get((s["start"], s["end"]))  # the span is a replaced unit
        new_spans.append({**s, "start": start, "end": start + len(new) if new is not None else moved(s["end"])})
    return {"id": (*example["id"], "abbreviated"), "text": new_text + text[position:], "spans": new_spans}


def abbreviated_copies(examples: list[Example], seed: int) -> list[Example]:
    """An abbreviated copy (`abbreviate_units`) of each example that has a unit written in full."""
    rng = random.Random(seed)
    return [copy for copy in (abbreviate_units(example, rng) for example in examples) if copy is not None]


def kfold_recipes(n_recipes: int, n_folds: int, seed: int) -> list[list[int]]:
    """Splits TASTEset's recipes into n_folds disjoint folds of equal size (up to one recipe), by recipe, so that
    the lines of one recipe never end up on both sides of a train/dev split."""
    recipes = list(range(n_recipes))
    random.Random(seed).shuffle(recipes)
    return [sorted(recipes[i::n_folds]) for i in range(n_folds)]


# Training labels

def encode_labels(
    word_ids: Sequence[int | None], offsets: Sequence[tuple[int, int]], spans: Sequence[Span],
) -> tuple[list[int], int]:
    """BIO label ids for one tokenized line, and the number of spans lost.
    A word is labelled at its first subword; every other token, and the special tokens, get IGNORE. A word gets
    the label of the span it starts in: B- if the previous word did not start in the same span, I- if it did, and
    O outside every span. A span no word starts in cannot be represented and is lost: e.g. "cups" in "2cups", or
    a span after the truncation point."""
    labels = [IGNORE] * len(word_ids)
    seen_words: set[int] = set()
    covered: set[int] = set()  # the spans some word starts in
    previous = None  # the span the previous word started in
    for i, word in enumerate(word_ids):
        if word is None or word in seen_words:
            continue
        seen_words.add(word)
        containing = [n for n, s in enumerate(spans) if s["start"] <= offsets[i][0] < s["end"]]
        covered.update(containing)
        span = containing[0] if containing else None
        if span is None:
            labels[i] = LABEL2ID["O"]
        else:
            labels[i] = LABEL2ID[f"{'I' if span == previous else 'B'}-{spans[span]['label']}"]
        previous = span
    return labels, len(spans) - len(covered)


def encode(tokenizer, examples: list[Example], max_length: int) -> tuple[list[dict], int]:
    """Tokenized examples with BIO labels, ready for the data collator, and the number of spans lost."""
    features, lost = [], 0
    for example in examples:
        encoding = tokenizer(example["text"], truncation=True, max_length=max_length, return_offsets_mapping=True)
        labels, n_lost = encode_labels(encoding.word_ids(), encoding["offset_mapping"], example["spans"])
        lost += n_lost
        features.append({"input_ids": encoding["input_ids"], "attention_mask": encoding["attention_mask"], "labels": labels})
    return features, lost


def _entities(tags: list[list[str]], types: list[str]) -> set[tuple]:
    """(line, type, first word, last word) of every entity of the given types. Tags are decoded as at inference:
    an I- tag that does not continue an entity of its type starts a new one (seqeval's default mode)."""
    from seqeval.metrics.sequence_labeling import get_entities

    return {(n, *e) for n, line in enumerate(tags) for e in get_entities(line) if e[0] in types}


def entity_f1(true_tags: list[list[str]], pred_tags: list[list[str]], types: list[str]) -> float:
    """Micro F1 over the entities of the given types, where an entity counts only if its type, first and last
    word all match."""
    true, pred = _entities(true_tags, types), _entities(pred_tags, types)
    return 2 * len(true & pred) / (len(true) + len(pred)) if true or pred else 0.0


def type_counts(true_tags: list[list[str]], pred_tags: list[list[str]]) -> dict[str, int]:
    """Per TASTEset type, the matched (`{type}_tp`), gold (`{type}_true`) and predicted (`{type}_pred`) entities,
    matched as in entity_f1. Counts rather than F1, so that folds can be pooled and a type absent from a fold is
    not scored 0."""
    true, pred = _entities(true_tags, TYPES), _entities(pred_tags, TYPES)
    counts = {}
    for t in TYPES:
        true_t, pred_t = {e for e in true if e[1] == t}, {e for e in pred if e[1] == t}
        counts |= {f"{t}_tp": len(true_t & pred_t), f"{t}_true": len(true_t), f"{t}_pred": len(pred_t)}
    return counts


def compute_metrics(eval_pred) -> dict[str, float]:
    """Dev F1 for the Trainer, on the first subword of each word (the tokens with a label): over all TASTEset types
    (`f1`, used for model selection) and over the core types the extraction is scored on (`f1_core`), plus the
    per-type entity counts (`type_counts`)."""
    logits, label_ids = eval_pred
    true_tags, pred_tags = [], []
    for line_logits, line_labels in zip(logits, label_ids):
        words = line_labels != IGNORE
        true_tags.append([LABELS[i] for i in line_labels[words]])
        pred_tags.append([LABELS[i] for i in line_logits[words].argmax(-1)])
    return {"f1": entity_f1(true_tags, pred_tags, TYPES), "f1_core": entity_f1(true_tags, pred_tags, CORE_LABELS),
            **type_counts(true_tags, pred_tags)}


# --- Inference --------------------------------------------------------------------------------------------------

def split_digits(backend) -> None:
    """Makes a fast tokenizer's backend (a tokenizers.Tokenizer) also end words where digits meet letters:
    "1/2oz" -> "1/2", "oz" and "200g" -> "200", "g". The corpus often writes a unit without a space after its
    amount (cleaning leaves it), but the model was trained on TASTEset, which almost always has the space. A word
    gets one label, so "200g" would be one QUANTITY with no UNIT. The words keep their offsets into the original
    text. The cost: a name that starts with digits is split too ("7up" -> "7", "up")."""
    from tokenizers import pre_tokenizers

    backend.pre_tokenizer = pre_tokenizers.Sequence([backend.pre_tokenizer, pre_tokenizers.Digits(individual_digits=False)])


def load_pipeline(model_dir=MODEL_DIR, batch_size: int = 32):
    """The trained model as a token-classification pipeline that returns whole-word spans, with words also split
    where digits meet letters (`split_digits`). The pipeline only groups subwords into words correctly for
    tokenizers that mark word-internal pieces (WordPiece's `##`); for others it guesses words from whitespace, so
    this is checked."""
    import torch
    from tokenizers.models import WordPiece
    from transformers import pipeline

    tagger = pipeline(
        "token-classification", model=str(model_dir), aggregation_strategy="first", batch_size=batch_size,
        device=0 if torch.cuda.is_available() else -1,
    )
    backend = getattr(tagger.tokenizer, "backend_tokenizer", None)  # the fast tokenizer, from the tokenizers library
    assert backend is not None and isinstance(backend.model, WordPiece) and backend.model.continuing_subword_prefix == "##"
    split_digits(backend)
    return tagger


def label_recipes(tagger, recipes: list[str]) -> list[list[ScoredSpan]]:
    """Predicted spans for each recipe's `ingredients` string, with offsets into the whole string, like the gold.
    Each span's score is the mean probability of its words' predicted labels."""
    flat = [(r, offset, line) for r, text in enumerate(recipes) for offset, line in split_lines(text)]
    out: list[list[ScoredSpan]] = [[] for _ in recipes]
    for (r, offset, line), entities in zip(flat, tagger([line for _, _, line in flat])):
        out[r].extend(
            shift({
                "start": e["start"], "end": e["end"], "label": e["entity_group"],
                "text": line[e["start"] : e["end"]], "score": float(e["score"]),
            }, offset)
            for e in entities
        )
    return out
