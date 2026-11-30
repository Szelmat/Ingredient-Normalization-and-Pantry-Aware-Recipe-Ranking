"""Labels ingredient lines with ingredient-parser (https://github.com/strangetom/ingredient-parser) and converts
the result to the project's common span format: character offsets into the recipe's original `ingredients` string,
with TASTEset labels, the same as the Label Studio gold export.

ingredient-parser normalises a line before tagging it (fractions become "#1$2", plurals are singularised, ranges and
units are rewritten, price notes are removed), so its tokens are not substrings of the input. Each token is located
in the original line by a character alignment, then consecutive tokens are merged into spans."""

import difflib
import re
from dataclasses import asdict, dataclass

from ingredient_parser import inspect_parser

from src.predictions import PredictedSpan, shift, split_lines

PARSER_VERSION = "2.10.0"  # a different version gives different labels, so the prediction file must be bumped


class ParserSpan(PredictedSpan):
    source_labels: list[str]  # the parser's own labels of the span's tokens

# ingredient-parser label -> TASTEset label; None means the token is not part of any span.
# NAME_MOD is a modifier shared by several names ("fresh" in "fresh basil or parsley"). The next name starts with
# B_NAME_TOK, so it cannot join that FOOD span; it gets the label TASTEset gives such modifiers, as for SIZE.
LABEL_MAP: dict[str, str | None] = {
    "QTY": "QUANTITY",
    "UNIT": "UNIT",
    "B_NAME_TOK": "FOOD",
    "I_NAME_TOK": "FOOD",
    "NAME_VAR": "FOOD",
    "NAME_MOD": "PHYSICAL_QUALITY",
    "SIZE": "PHYSICAL_QUALITY",
    "PREP": "PROCESS",
    "PURPOSE": "PURPOSE",
    "NAME_SEP": None,
    "COMMENT": None,
    "PUNC": None,
}

# Tokens that end a span instead of joining it, for every label but FOOD: the parser labels "cooked and chopped"
# as one PREP run, while TASTEset and the gold label "cooked" and "chopped" separately. A FOOD span keeps them
# ("macaroni and cheese"), since the parser marks where a new name starts with B_NAME_TOK.
CONJUNCTIONS = {"and", "or", "and/or", "&"}

_FRACTION = re.compile(r"(\d*)#(\d+)\$(\d+)")
_NUMBER = r"\d+(?:\.\d+|/\d+| \d+/\d+)?"
_RANGE_TOKEN = re.compile(rf"{_NUMBER}-{_NUMBER}%?")
_RANGE_TEXT = re.compile(rf"{_NUMBER}\s*(?:-|to)\s*{_NUMBER}%?", re.IGNORECASE)


@dataclass(frozen=True)
class Token:
    start: int | None  # None if the token could not be located in the original line
    end: int | None
    text: str  # the token as the parser saw it, after normalisation
    label: str
    score: float


def _surface_form(token: str) -> str:
    """Undoes the parser's fraction encoding, so the token can be matched against the original text:
    "#1$2" -> "1/2", "1#1$2" -> "1 1/2"."""
    return _FRACTION.sub(lambda m: f"{m[1]} {m[2]}/{m[3]}".lstrip(), token)


def align_tokens(line: str, tokens: list[str]) -> list[tuple[int, int] | None]:
    """Returns the (start, end) of each token in line, or None for a token with no character in line
    (e.g. a unit the parser inserted when collapsing a range).

    The tokens are joined with spaces and aligned to line character by character, case-insensitively.
    A token's span covers its first to last aligned character, then grows over adjacent letters and digits
    that no other token claimed, so the singular "cup" covers "cups" and "leaf" covers "leaves"."""
    forms = [_surface_form(t) for t in tokens]
    joined, offsets = "", []
    for form in forms:
        offsets.append(len(joined))
        joined += form + " "

    owner = [-1] * len(joined)  # index of the token each character of joined belongs to
    for i, (offset, form) in enumerate(zip(offsets, forms)):
        owner[offset : offset + len(form)] = [i] * len(form)

    matcher = difflib.SequenceMatcher(None, joined.lower(), line.lower(), autojunk=False)
    positions: list[list[int]] = [[] for _ in tokens]
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            if owner[a + k] >= 0 and not line[b + k].isspace():
                positions[owner[a + k]].append(b + k)

    claimed = [False] * len(line)
    for pos in positions:
        for p in pos:
            claimed[p] = True

    spans: list[tuple[int, int] | None] = []
    for pos in positions:
        if not pos:
            spans.append(None)
            continue
        start, end = min(pos), max(pos) + 1
        if line[start].isalnum():
            while start > 0 and line[start - 1].isalnum() and not claimed[start - 1]:
                start -= 1
        if line[end - 1].isalnum():
            while end < len(line) and line[end].isalnum() and not claimed[end]:
                end += 1
        # The parser strips the period of an abbreviated unit ("tsp." -> "tsp"). A period no token claims is one
        # it stripped, so it belongs to the word before it, as in TASTEset and the gold.
        if end < len(line) and line[end] == "." and not claimed[end] and line[end - 1].isalpha():
            end += 1
        for p in range(start, end):
            claimed[p] = True
        spans.append((start, end))

    # The parser collapses "3 to 4" and "3 - 4" into the single token "3-4", of which the alignment may find only
    # part. Such a token takes the whole range written in the line, if no other token claimed any of it.
    for i, form in enumerate(forms):
        aligned = spans[i]
        if aligned is None or not _RANGE_TOKEN.fullmatch(form):
            continue
        start, end = aligned
        own = set(range(start, end))
        for match in _RANGE_TEXT.finditer(line):
            if match.start() <= start and end <= match.end():
                if all(not claimed[p] or p in own for p in range(*match.span())):
                    spans[i] = match.span()
                break
    return spans


def tag_line(line: str) -> list[Token]:
    """Runs the parser on one line and returns its labelled tokens with offsets into line."""
    labelled = inspect_parser(line).PostProcessor.tokens
    spans = align_tokens(line, [t.text for t in labelled])
    return [
        Token(start=s[0] if s else None, end=s[1] if s else None, text=t.text, label=t.label, score=float(t.score))
        for t, s in zip(labelled, spans)
    ]


def tokens_to_spans(line: str, tokens: list[Token]) -> list[ParserSpan]:
    """Merges consecutive tokens with the same TASTEset label into spans with offsets into line.
    A B_NAME_TOK starts a new FOOD span, and a conjunction or an unaligned token ends the current span.
    A period right after a unit is the unit's abbreviation period ("c." for cup, which the parser keeps as PUNC)
    and joins the UNIT span, as in TASTEset and the gold."""
    spans: list[ParserSpan] = []
    current: ParserSpan | None = None
    for token in tokens:
        if (
            current is not None and current["label"] == "UNIT"
            and token.label == "PUNC" and token.text == "." and token.start == current["end"] and token.end is not None
        ):
            current["end"] = token.end
            continue
        label = LABEL_MAP[token.label]
        is_conjunction = label != "FOOD" and token.text.lower() in CONJUNCTIONS
        if label is None or token.start is None or token.end is None or is_conjunction:
            current = None
            continue
        if current is not None and current["label"] == label and token.label != "B_NAME_TOK":
            current["end"] = token.end
            current["source_labels"].append(token.label)
        else:
            current = {"start": token.start, "end": token.end, "label": label, "text": "", "source_labels": [token.label]}
            spans.append(current)
    for span in spans:  # the text is only known once the span is complete
        span["text"] = line[span["start"] : span["end"]]
    return spans


def label_recipe(ingredients: str) -> tuple[list[ParserSpan], list[dict]]:
    """Labels every line of a recipe's `ingredients` string. Returns (spans, tokens), both with offsets into
    the whole string, like the gold. The tokens are kept so that spans can be rebuilt with other merging rules
    without running the parser again."""
    spans: list[ParserSpan] = []
    tokens: list[dict] = []
    for offset, line in split_lines(ingredients):
        line_tokens = tag_line(line)
        spans += [shift(span, offset) for span in tokens_to_spans(line, line_tokens)]
        tokens += [_shift_token(token, offset) for token in line_tokens]
    return spans, tokens


def _shift_token(token: Token, offset: int) -> dict:
    """The token as a dict, with its offsets (if it was located) moved by offset."""
    if token.start is None or token.end is None:
        return asdict(token)
    return asdict(token) | {"start": token.start + offset, "end": token.end + offset}
