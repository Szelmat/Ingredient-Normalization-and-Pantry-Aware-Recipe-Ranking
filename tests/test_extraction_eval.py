import sys
from pathlib import Path

# Add project root (parent of tests/) to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import extraction_eval as ee
from src.predictions import Span

LABELS = ["QUANTITY", "UNIT", "FOOD"]


def span(start: int, end: int, label: str) -> Span:
    return {"start": start, "end": end, "label": label}


# "2 cups brown sugar": gold FOOD is "sugar", "brown" is COLOR (not scored)
GOLD = {1: [span(0, 1, "QUANTITY"), span(2, 6, "UNIT"), span(7, 12, "COLOR"), span(13, 18, "FOOD")]}


def test_lenient_food_snaps_a_longer_span_over_unscored_words():
    pred = {1: [span(0, 1, "QUANTITY"), span(2, 6, "UNIT"), span(7, 18, "FOOD")]}
    scores, snapped = ee.evaluate(GOLD, pred, LABELS)
    assert snapped == 1
    assert scores.filter(scheme="strict", label="overall")["f1"][0] == 1.0


def test_lenient_food_does_not_snap_over_a_scored_span():
    pred = {1: [span(0, 1, "QUANTITY"), span(2, 18, "FOOD")]}  # swallows the UNIT
    _, snapped = ee.evaluate(GOLD, pred, LABELS)
    assert snapped == 0


def test_document_counts_match_nervaluate_strict():
    pred = {1: [span(0, 1, "QUANTITY"), span(2, 5, "UNIT"), span(13, 18, "FOOD"), span(7, 12, "FOOD")]}
    scores, _ = ee.evaluate(GOLD, pred, LABELS, lenient_food=False)
    counts = ee.document_counts(GOLD, pred, LABELS, lenient_food=False)
    correct, predicted, gold = (int(counts[column].sum()) for column in ("correct", "predicted", "gold"))
    f1 = 2 * correct / (predicted + gold)
    assert abs(f1 - scores.filter(scheme="strict", label="overall")["f1"][0]) < 1e-12


def test_bootstrap_of_identical_systems_has_zero_difference():
    gold = {i: GOLD[1] for i in range(5)}
    pred = {i: [span(0, 1, "QUANTITY")] for i in range(5)}
    counts = ee.document_counts(gold, pred, LABELS)
    result = ee.bootstrap_f1({"a": counts, "b": counts}, reference="a", n=50)
    overall = result.filter(label="overall", system="b")
    assert overall["diff low"][0] == overall["diff high"][0] == 0.0
    assert overall["f1 low"][0] <= overall["f1"][0] <= overall["f1 high"][0]


def test_by_line_splits_spans_and_keeps_recipe_offsets():
    texts = {1: "2 cups flour\n1 egg\n"}
    spans = {1: [span(0, 1, "QUANTITY"), span(7, 12, "FOOD"), span(15, 18, "FOOD")]}
    lines = ee.by_line(spans, texts)
    assert list(lines) == [(1, 0), (1, 1)]
    assert lines[1, 1] == [span(15, 18, "FOOD")]
