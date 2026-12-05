"""Labels the extraction sample with one extraction system and freezes its prediction file.
Run once per system from the project root:
python -m scripts.predict --system {ingredient-parser,transformer,qwen3-1shot,qwen3-1shot-mixed}
The transformer needs the model trained by scripts/train_transformer.py, the qwen3 systems a running Ollama server
with the model pulled (ollama pull qwen3:8b)."""

import argparse
from importlib.metadata import version

import polars as pl

from src import io, predictions

TOKEN = pl.Struct({"start": pl.Int64, "end": pl.Int64, "text": pl.String, "label": pl.String, "score": pl.Float64})


def ingredient_parser(texts: list[str]) -> pl.DataFrame:
    """Spans, plus the parser's own tokens with their offsets, for checking the alignment."""
    from src import ingredient_parser_baseline as baseline

    installed = version("ingredient_parser_nlp")
    if installed != baseline.PARSER_VERSION:
        raise RuntimeError(f"ingredient-parser {installed} is installed, expected {baseline.PARSER_VERSION}")
    spans, tokens = zip(*(baseline.label_recipe(text) for text in texts))
    return pl.DataFrame([
        pl.Series("spans", spans, dtype=predictions.span_dtype(source_labels=pl.List(pl.String))),
        pl.Series("tokens", tokens, dtype=pl.List(TOKEN)),
    ])


def transformer(texts: list[str]) -> pl.DataFrame:
    """Spans with the mean probability of their words' predicted labels."""
    from src import transformer_extractor

    spans = transformer_extractor.label_recipes(transformer_extractor.load_pipeline(), texts)
    return pl.DataFrame([pl.Series("spans", spans, dtype=predictions.span_dtype(score=pl.Float64))])


ENTITY = pl.Struct({"text": pl.String, "label": pl.String})


def llm(texts: list[str], example_set: str) -> pl.DataFrame:
    """Spans, the entities whose text was not found in the recipe, and the model's raw answer. Answers are cached
    per recipe in data/interim, so an interrupted run goes on where it stopped; the cache is only read for the same
    model digest and example set."""
    import json

    from src import llm_extractor
    from tqdm import tqdm

    digest = llm_extractor.check_model()
    examples = llm_extractor.load_examples(example_set)
    cache_path = io.INTERIM_DIR / "llm_answers" / f"{llm_extractor.MODEL.replace(':', '-')}_{example_set}.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["digest"] == digest:
                cached[record["ingredients"]] = record["answer"]

    spans, unaligned, answers = [], [], []
    with cache_path.open("a", encoding="utf-8") as cache:
        for text in tqdm(texts, desc=f"{llm_extractor.MODEL}, {example_set}"):
            if text not in cached:
                cached[text] = llm_extractor.ask(llm_extractor.build_messages(text, examples))
                cache.write(json.dumps({"digest": digest, "ingredients": text, "answer": cached[text]}) + "\n")
                cache.flush()
            found, missing = llm_extractor.align(text, llm_extractor.parse_answer(cached[text]))
            spans.append(found)
            unaligned.append(missing)
            answers.append(cached[text])
    return pl.DataFrame([
        pl.Series("spans", spans, dtype=predictions.span_dtype()),
        pl.Series("unaligned", unaligned, dtype=pl.List(ENTITY)),
        pl.Series("answer", answers, dtype=pl.String),
    ])


# Each system takes the recipes' `ingredients` strings and returns one row per recipe, with a `spans` column.
LABELERS = {
    "ingredient-parser": ingredient_parser,
    "transformer": transformer,
    "qwen3-1shot": lambda texts: llm(texts, example_set="1shot"),
    "qwen3-1shot-mixed": lambda texts: llm(texts, example_set="1shot-mixed"),
}
assert list(LABELERS) == predictions.SYSTEMS + predictions.EXPERIMENTS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True, choices=predictions.SYSTEMS + predictions.EXPERIMENTS)
    system = parser.parse_args().system

    sample = predictions.read_sample()
    df = sample.hstack(LABELERS[system](sample["ingredients"].to_list()))
    predictions.write(df, system)
    print(f"{df.height} recipes, {df['spans'].list.len().sum()} spans "
          f"-> {predictions.path(system).relative_to(io.ROOT_DIR)}")


if __name__ == "__main__":
    main()
