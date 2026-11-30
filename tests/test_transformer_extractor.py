import json
import random
import sys
from pathlib import Path

import polars as pl

# Add project root (parent of tests/) to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import transformer_extractor as extractor
from src.transformer_extractor import Example
from src.predictions import Span

# A fake tokenization of "2 cups brown sugar." with "cups" split into two subwords, and [CLS]/[SEP] at the ends.
WORD_IDS = [None, 0, 1, 1, 2, 3, 4, None]
OFFSETS = [(0, 0), (0, 1), (2, 4), (4, 6), (7, 12), (13, 18), (18, 19), (0, 0)]
SPANS: list[Span] = [
    {"start": 0, "end": 1, "label": "QUANTITY"},
    {"start": 2, "end": 6, "label": "UNIT"},
    {"start": 7, "end": 18, "label": "FOOD"},
]


def ids(*labels):
    return [extractor.IGNORE if label is None else extractor.LABEL2ID[label] for label in labels]


def test_encode_labels_only_first_subwords_and_bio():
    assert extractor.encode_labels(WORD_IDS, OFFSETS, SPANS) == (
        ids(None, "B-QUANTITY", "B-UNIT", None, "B-FOOD", "I-FOOD", "O", None), 0
    )


def test_adjacent_spans_of_one_label_both_start_with_b():
    # "salt pepper" with two FOOD spans: the second word starts a new span, so it is B-, not I-.
    spans: list[Span] = [{"start": 0, "end": 4, "label": "FOOD"}, {"start": 5, "end": 11, "label": "FOOD"}]
    labels, _ = extractor.encode_labels([None, 0, 1, None], [(0, 0), (0, 4), (5, 11), (0, 0)], spans)
    assert labels == ids(None, "B-FOOD", "B-FOOD", None)


def test_encode_labels_counts_spans_no_word_starts_in():
    # "2cups" is one word starting at 0, so the UNIT span "cups" (1-5) cannot be tagged.
    spans: list[Span] = [{"start": 0, "end": 1, "label": "QUANTITY"}, {"start": 1, "end": 5, "label": "UNIT"}]
    assert extractor.encode_labels([None, 0, None], [(0, 0), (0, 5), (0, 0)], spans) == (ids(None, "B-QUANTITY", None), 1)


def test_tasteset_lines_split_offsets_and_discontinuous_entities():
    tasteset = pl.DataFrame({"ingredients": ["2 cups flour\n1 egg yolk, beaten\n"], "ingredients_entities": [json.dumps([
        {"span": "[(0, 1), ]", "type": "QUANTITY", "entity": "2"},
        {"span": "[(7, 12), ]", "type": "FOOD", "entity": "flour"},
        {"span": "[(15, 18), (19, 23), ]", "type": "FOOD", "entity": "egg yolk"},
    ])]})
    lines = extractor.tasteset_lines(tasteset, [0])
    assert [ex["text"] for ex in lines] == ["2 cups flour", "1 egg yolk, beaten"]
    assert lines[1]["id"] == (0, 1)
    assert [(lines[1]["text"][s["start"]:s["end"]], s["label"]) for s in lines[1]["spans"]] == [
        ("egg", "FOOD"), ("yolk", "FOOD")
    ]


def test_kfold_recipes_partitions_into_equal_deterministic_folds():
    folds = extractor.kfold_recipes(1000, 5, seed=1)
    assert [len(f) for f in folds] == [200] * 5
    assert sorted(r for f in folds for r in f) == list(range(1000))  # every recipe in exactly one fold
    assert folds == extractor.kfold_recipes(1000, 5, seed=1)


def test_abbreviate_units_shifts_spans_and_keeps_the_period():
    example: Example = {"id": (0, 0), "text": "2 cups flour, 1 tablespoon sugar", "spans": [
        {"start": 0, "end": 1, "label": "QUANTITY"}, {"start": 2, "end": 6, "label": "UNIT"},
        {"start": 7, "end": 12, "label": "FOOD"}, {"start": 14, "end": 15, "label": "QUANTITY"},
        {"start": 16, "end": 26, "label": "UNIT"}, {"start": 27, "end": 32, "label": "FOOD"},
    ]}
    copy = extractor.abbreviate_units(example, random.Random(0))
    assert copy is not None
    pieces = [(copy["text"][s["start"]:s["end"]], s["label"]) for s in copy["spans"]]
    assert [p for p in pieces if p[1] != "UNIT"] == [("2", "QUANTITY"), ("flour", "FOOD"), ("1", "QUANTITY"), ("sugar", "FOOD")]
    units = [p[0] for p in pieces if p[1] == "UNIT"]
    assert units[0] in extractor.ABBREVIATIONS["cup"] and units[1] in extractor.ABBREVIATIONS["tablespoon"]
    assert copy["id"] == (0, 0, "abbreviated")
    assert example["text"] == "2 cups flour, 1 tablespoon sugar"  # the original is not changed


def test_split_digits_ends_words_between_digits_and_letters():
    from tokenizers import Tokenizer, models, pre_tokenizers

    backend = Tokenizer(models.WordPiece({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()  # the pre-tokenizer of both base models
    extractor.split_digits(backend)
    text = "1/2oz butter (200g)"
    words = backend.pre_tokenizer.pre_tokenize_str(text)
    assert [w for w, _ in words] == ["1", "/", "2", "oz", "butter", "(", "200", "g", ")"]
    assert all(text[start:end] == w for w, (start, end) in words)  # offsets still point into the original text


def test_abbreviated_copies_skips_lines_without_a_full_unit():
    lines: list[Example] = [
        {"id": (0, 0), "text": "2 eggs", "spans": [{"start": 0, "end": 1, "label": "QUANTITY"}]},
        {"id": (0, 1), "text": "1 cup milk", "spans": [{"start": 2, "end": 5, "label": "UNIT"}]},
    ]
    (copy,) = extractor.abbreviated_copies(lines, seed=1)
    assert copy["id"] == (0, 1, "abbreviated") and copy["text"].endswith(" milk")
