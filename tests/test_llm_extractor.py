import json
import sys
from pathlib import Path

import pytest

# Add project root (parent of tests/) to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import llm_extractor as llm

RECIPE = "1 cup brown sugar\n1 teaspoon salt\n1 egg, beaten\n"


def entity(text, label):
    return {"text": text, "label": label}


def test_align_tells_repeated_words_apart_by_order():
    entities = [
        entity("1", "QUANTITY"), entity("cup", "UNIT"), entity("brown", "COLOR"), entity("sugar", "FOOD"),
        entity("1", "QUANTITY"), entity("teaspoon", "UNIT"), entity("salt", "FOOD"),
        entity("1", "QUANTITY"), entity("egg", "FOOD"), entity("beaten", "PROCESS"),
    ]
    spans, unaligned = llm.align(RECIPE, entities)
    assert unaligned == []
    assert [(s["start"], s["text"]) for s in spans if s["text"] == "1"] == [(0, "1"), (18, "1"), (34, "1")]
    assert all(RECIPE[s["start"] : s["end"]] == s["text"] for s in spans)


def test_align_matches_whole_words_only():
    # "salt" must not be found inside "unsalted".
    spans, unaligned = llm.align("1 cup unsalted butter", [entity("salt", "FOOD")])
    assert spans == [] and unaligned == [entity("salt", "FOOD")]


def test_align_finds_an_out_of_order_entity_without_skipping_ahead():
    # "grated" is listed after "cheese"; it is found before it, and "1" after it still lines up.
    text = "2 tbsp grated cheese\n1 egg"
    entities = [entity("cheese", "FOOD"), entity("grated", "PROCESS"), entity("1", "QUANTITY")]
    spans, _ = llm.align(text, entities)
    assert [(s["text"], s["start"]) for s in spans] == [("cheese", 14), ("grated", 7), ("1", 21)]


def test_align_does_not_reuse_a_taken_occurrence():
    # The second "salt" is out of order: the only free occurrence is gone, so it is unaligned.
    spans, unaligned = llm.align("salt\npepper", [entity("pepper", "FOOD"), entity("salt", "FOOD"), entity("salt", "FOOD")])
    assert [s["text"] for s in spans] == ["pepper", "salt"]
    assert unaligned == [entity("salt", "FOOD")]


def test_align_reports_normalised_text_as_unaligned():
    # TASTEset-style "1⁄2" rewritten by the model as "1/2" is not in the text.
    spans, unaligned = llm.align("1⁄2 cup milk", [entity("1/2", "QUANTITY"), entity("milk", "FOOD")])
    assert [s["text"] for s in spans] == ["milk"]
    assert unaligned == [entity("1/2", "QUANTITY")]


def test_align_keeps_punctuation_at_the_edges():
    spans, _ = llm.align("2 tbsp. butter (melted)", [entity("tbsp.", "UNIT")])
    assert spans == [{"start": 2, "end": 7, "text": "tbsp.", "label": "UNIT"}]


def test_example_answer_orders_by_start_and_rejects_multi_span():
    text = "2 cups fresh basil"
    entities = [
        {"span": "[(13, 18), ]", "type": "FOOD", "entity": "basil"},
        {"span": "[(0, 1), ]", "type": "QUANTITY", "entity": "2"},
    ]
    assert llm.example_answer(text, entities) == [entity("2", "QUANTITY"), entity("basil", "FOOD")]
    with pytest.raises(ValueError):
        llm.example_answer(text, [{"span": "[(0, 1), (13, 18), ]", "type": "FOOD", "entity": "2 basil"}])


def test_example_answer_aligns_back_to_its_own_spans():
    # The answer format loses the offsets; aligning it must give them back.
    text = "1 cup flour\n1 cup sugar"
    entities = [
        {"span": "[(0, 1), ]", "type": "QUANTITY", "entity": "1"},
        {"span": "[(6, 11), ]", "type": "FOOD", "entity": "flour"},
        {"span": "[(12, 13), ]", "type": "QUANTITY", "entity": "1"},
        {"span": "[(18, 23), ]", "type": "FOOD", "entity": "sugar"},
    ]
    spans, unaligned = llm.align(text, llm.example_answer(text, entities))
    assert unaligned == []
    assert [(s["start"], s["end"]) for s in spans] == [(0, 1), (6, 11), (12, 13), (18, 23)]


def test_build_messages_puts_examples_as_earlier_turns():
    examples = [("2 eggs\n", [entity("2", "QUANTITY"), entity("eggs", "FOOD")])]
    messages = llm.build_messages(RECIPE, examples)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert json.loads(messages[2]["content"]) == {"entities": examples[0][1]}
    assert messages[-1]["content"] == RECIPE.strip("\n")
    assert all(label in messages[0]["content"] for label in llm.TYPES)


def test_parse_answer():
    answer = json.dumps({"entities": [{"text": "salt", "label": "FOOD"}]})
    assert llm.parse_answer(answer) == [entity("salt", "FOOD")]
