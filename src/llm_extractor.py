"""In-context ingredient extraction with a local instruction-tuned LLM (Qwen3-8B, run by Ollama), with its output in
the common span format: character offsets into the recipe's `ingredients` string, with TASTEset labels.

The model is not trained. It gets the 15 TASTEset labels with a short definition each, and an example set of worked examples (EXAMPLE_SETS):
TASTEset recipes with their gold entities, as earlier turns of the chat (user: the recipe, assistant: its entities).
With one example this is one-shot learning, with several few-shot (Brown et al., 2020, "Language Models are
Few-Shot Learners"). The model sees the same source of labeling knowledge as the fine-tuned encoders, TASTEset, and
nothing of this project's annotation protocol.

The model answers per recipe with its entities in order of appearance, each as the exact text and a label; Ollama's
structured output constrains the answer to that JSON schema and the labels to the 15 types. The text is then found
in the recipe (`align`). An entity whose text is not in the recipe, e.g. because the model normalised "1⁄2" to "1/2",
gets no span: it is kept in the prediction file as unaligned, and in the evaluation it counts as a missed entity.

Decoding is greedy (temperature 0) with a fixed seed and without Qwen3's thinking mode, so a rerun with the same
model gives the same answers. The model is pinned by its Ollama digest (MODEL_DIGEST)."""

import json
import re
import urllib.request
from typing import TypedDict

from src.predictions import PredictedSpan

MODEL = "qwen3:8b"
# The digest of the model's weights in Ollama (`ollama list`), checked before every run.
MODEL_DIGEST = "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41"  # Q4_K_M, 5.2 GB
OLLAMA_URL = "http://localhost:11434"
SEED = 1
# Prompt plus answer for a recipe; the one-shot prompt is about 1,000 tokens, the longest answers about 2,000.
CONTEXT_TOKENS = 8192

TYPES = [
    "FOOD", "QUANTITY", "UNIT", "PROCESS", "PHYSICAL_QUALITY", "COLOR", "TRADE_NAME", "TASTE", "PURPOSE",
    "EXAMPLE", "DIET", "PART", "POSSIBLE_SUBSTITUTE", "EXCLUDED", "EXCLUSIVE",
]

# One line per label: what it marks, with examples among the label's most frequent entities in TASTEset.
LABEL_DEFINITIONS = {
    "QUANTITY": "an amount or number, e.g. 1, 1/2, 1⁄4, 2-3",
    "UNIT": "a unit of measure or a container, e.g. cup, teaspoons, ounce, pound, can, bag, cloves",
    "FOOD": "the food itself, e.g. salt, butter, olive oil, chicken broth, penne pasta",
    "PROCESS": "how the food is processed or prepared, e.g. chopped, shredded, ground, grated, peeled, drained",
    "PHYSICAL_QUALITY": "a physical property, size or state of the food, e.g. fresh, large, frozen, dried, boneless",
    "COLOR": "a color, e.g. white, black, green, brown, red",
    "TASTE": "a taste, e.g. sweet, sweetened, unsalted, semi-sweet, sharp, mild",
    "PART": "the part of a food that is used, e.g. breasts, thighs, whites, yolks, zest",
    "TRADE_NAME": "a brand or trade name, e.g. Kraft, Cool Whip, Oreo, Splenda, Jell-O",
    "PURPOSE": "what the food is used for, e.g. for garnish, for serving, for frying, for dusting",
    "DIET": "a dietary property, e.g. low-fat, light, organic, dairy-free, gluten-free",
    "EXAMPLE": "an example of a general food given in the text, e.g. onion and bell pepper in "
    "'vegetables (such as onion, bell pepper)'",
    "POSSIBLE_SUBSTITUTE": "a food that can replace the food, e.g. ground turkey in 'ground beef or ground turkey'",
    "EXCLUDED": "a food that must not be used, e.g. margarine in 'butter (not margarine)'",
    "EXCLUSIVE": "a food that must be the only one used, e.g. butter in 'only butter'",
}
assert set(LABEL_DEFINITIONS) == set(TYPES)

SYSTEM_PROMPT = (
    "You label the ingredient lists of recipes for information extraction, with the labels of the TASTEset dataset. "
    "List every entity of the recipe in the order it appears in the text. Copy each entity's text exactly as it is "
    "written in the recipe, with the same spelling, capitalization, punctuation and fraction characters, and do not "
    "join words that are not next to each other. Words that fit no label are not listed.\n\nLabels:\n"
    + "\n".join(f"- {label}: {definition}" for label, definition in LABEL_DEFINITIONS.items())
)

# The answer's JSON schema, which Ollama's structured output enforces.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "label": {"type": "string", "enum": TYPES}},
                "required": ["text", "label"],
            },
        }
    },
    "required": ["entities"],
}

# The example sets: per name, the TASTEset recipes (row numbers in the corrected TASTEset) shown as worked
# examples, in this order. The system that uses a set is called f"qwen3-{name}".
# - 1shot: recipe 159 covers 9 of the 15 labels, more than any other recipe without multi-span entities except
#   recipe 48, whose labels are atypical (`vegetable` in `vegetable oil` as DIET, `no nuts` as EXAMPLE). It has no
#   mixed number and no range, and with it the model split most of them (`1 1/4` into `1` and `1/4`).
# - 1shot-mixed: recipe 764 has a mixed number at the start of a line (`1 1⁄2`) and a range (`1 -2`), each one
#   QUANTITY, and covers 8 labels, the most among the recipes without multi-span entities that have both.
EXAMPLE_SETS = {"1shot": [159], "1shot-mixed": [764]}


class Entity(TypedDict):
    """One entity in the model's answer."""

    text: str
    label: str


# --- Prompt -----------------------------------------------------------------------------------------------------


def example_answer(text: str, entities: list[dict]) -> list[Entity]:
    """A TASTEset recipe's gold entities (TASTEset's `ingredients_entities` records, with a "[(start, end), ]" span
    string each) in the answer format, ordered by start. Multi-span entities are not supported."""
    answer = []
    for entity in entities:
        spans = re.findall(r"\((\d+), (\d+)\)", entity["span"])
        if len(spans) != 1:
            raise ValueError(f"Multi-span entity {entity} cannot be an example")
        start, end = map(int, spans[0])
        answer.append((start, {"text": text[start:end], "label": entity["type"]}))
    return [entity for _, entity in sorted(answer, key=lambda pair: pair[0])]


def build_messages(ingredients: str, examples: list[tuple[str, list[Entity]]]) -> list[dict]:
    """The chat for one recipe: the instructions, each example as a user turn and the assistant's answer, then
    the recipe to label."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for text, answer in examples:
        messages.append({"role": "user", "content": text.strip("\n")})
        messages.append({"role": "assistant", "content": json.dumps({"entities": answer}, ensure_ascii=False)})
    messages.append({"role": "user", "content": ingredients.strip("\n")})
    return messages


def load_examples(example_set: str) -> list[tuple[str, list[Entity]]]:
    """The recipes of an example set of EXAMPLE_SETS from the corrected TASTEset, with their answers."""
    from src.tasteset import load_corrected

    if example_set not in EXAMPLE_SETS:
        raise ValueError(f"Unknown example set {example_set!r}, expected one of {list(EXAMPLE_SETS)}")
    tasteset = load_corrected()
    examples = []
    for row in EXAMPLE_SETS[example_set]:
        text, encoded = tasteset.row(row)
        examples.append((text, example_answer(text, json.loads(encoded))))
    return examples


# --- Alignment --------------------------------------------------------------------------------------------------


def _pattern(text: str) -> re.Pattern:
    """text as a whole word or words: it cannot start or end in the middle of a word."""
    before = r"(?<!\w)" if text[:1].isalnum() else ""
    after = r"(?!\w)" if text[-1:].isalnum() else ""
    return re.compile(before + re.escape(text) + after)


def align(ingredients: str, entities: list[Entity]) -> tuple[list[PredictedSpan], list[Entity]]:
    """Finds each entity's text in the recipe, as whole words. The entities are in order of appearance, so each is
    looked for from where the previous one was found, which tells repeated words apart ("1" on every line). An
    entity not found there is looked for from the start of the recipe, at an occurrence no other entity took,
    without moving on. Returns the spans, in the entities' order, and the entities that were not found."""
    spans, unaligned, taken, cursor = [], [], set(), 0
    for entity in entities:
        text = entity["text"].strip()
        if not text:
            unaligned.append(entity)
            continue
        pattern = _pattern(text)
        match = pattern.search(ingredients, cursor)
        if match is not None:
            cursor = match.end()
        else:
            match = next((m for m in pattern.finditer(ingredients) if m.span() not in taken), None)
        if match is None:
            unaligned.append(entity)
            continue
        taken.add(match.span())
        spans.append({"start": match.start(), "end": match.end(), "text": match.group(), "label": entity["label"]})
    return spans, unaligned


# --- Model ------------------------------------------------------------------------------------------------------


def _post(endpoint: str, payload: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        f"{OLLAMA_URL}/api/{endpoint}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def check_model() -> str:
    """The installed model's digest; raises if the model is missing or is not the pinned one."""
    with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=10) as response:
        models = {m["name"]: m["digest"] for m in json.loads(response.read())["models"]}
    if MODEL not in models:
        raise RuntimeError(f"{MODEL} is not installed: ollama pull {MODEL}")
    if MODEL_DIGEST is not None and models[MODEL] != MODEL_DIGEST:
        raise RuntimeError(f"{MODEL} has digest {models[MODEL]}, expected {MODEL_DIGEST}")
    return models[MODEL]


def ask(messages: list[dict], timeout: float = 1800) -> str:
    """The model's raw answer to the chat: greedy, seeded, without thinking, constrained to ANSWER_SCHEMA."""
    response = _post(
        "chat",
        {
            "model": MODEL,
            "messages": messages,
            "format": ANSWER_SCHEMA,
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "seed": SEED, "num_ctx": CONTEXT_TOKENS},
        },
        timeout,
    )
    return response["message"]["content"]


def parse_answer(answer: str) -> list[Entity]:
    """The entities of a raw answer. The schema is enforced, so a parse error means a truncated answer."""
    return [{"text": e["text"], "label": e["label"]} for e in json.loads(answer)["entities"]]
