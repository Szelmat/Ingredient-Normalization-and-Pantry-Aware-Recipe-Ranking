"""raw -> interim. Run once from the project root: python -m scripts.clean"""

from src import cleaning, io, profiling

RAW_PATH = io.RAW_DIR / "recipenlg_v1.csv"
TASTESET_PATH = io.RAW_DIR / "tasteset" / "TASTEset.csv"
CLEAN_PATH = io.INTERIM_DIR / "recipes_clean_v2.parquet"
# The scored TASTEset candidates and the removed copies, kept for the overlap analysis.
TASTESET_CANDIDATES_PATH = io.INTERIM_DIR / "tasteset_candidates_v2.json"
TASTESET_COPIES_PATH = io.INTERIM_DIR / "tasteset_copies_v2.json"


def main() -> None:
    # The row number in the raw file is the recipe's id ("index") from here on.
    raw = io.read_frame(RAW_PATH).with_row_index()
    clean = cleaning.clean_corpus(raw)
    raw_height = raw.height
    assert clean.height == raw_height, "Cleaning must not drop rows"
    changes = cleaning.ingredient_changes(raw, clean)
    del raw  # the copy matching needs the memory
    clean = cleaning.to_tasteset_format(clean)

    # TASTEset is our training and test data, so it must not leak into the corpus.
    # Matched after cleaning, since TASTEset writes "1/2", not "12".
    candidates = profiling.tasteset_candidates(clean, io.read_frame(TASTESET_PATH))
    copies = profiling.tasteset_copies(clean, candidates)
    clean = clean.join(copies.select("index"), on="index", how="anti")
    assert clean.height + copies.height == raw_height

    io.write_frame(candidates, TASTESET_CANDIDATES_PATH)
    io.write_frame(copies, TASTESET_COPIES_PATH)
    io.write_frame(clean, CLEAN_PATH)
    print(
        f"Cleaning changed the ingredients of {changes['recipes']} of {changes['all recipes']} recipes "
        f"({changes['recipes'] / changes['all recipes']:.2%}), {changes['lines']} of {changes['all lines']} "
        f"ingredient lines ({changes['lines'] / changes['all lines']:.2%})"
    )
    print(
        f"Removed {copies.height} copies of {copies['query_id'].n_unique()} TASTEset recipes, "
        f"wrote {clean.height} rows to {CLEAN_PATH.relative_to(io.ROOT_DIR)}"
    )


if __name__ == "__main__":
    main()
