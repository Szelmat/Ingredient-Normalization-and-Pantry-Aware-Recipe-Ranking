"""interim -> samples + corpus. Run once from the project root: python -m scripts.sample"""

import numpy as np
import polars as pl

from src import io, profiling, sampling, validation
from scripts.clean import CLEAN_PATH, TASTESET_PATH

SEED = 1
VERSION = "v3"
SAMPLE_SIZES = {"extraction": 100, "ranking": 100}


def main() -> None:
    df = io.read_frame(CLEAN_PATH)

    sets = sampling.sample_disjoint_sets(n_total=df.height, named_sizes=SAMPLE_SIZES, seed=SEED)
    overlap = validation.find_content_overlap(df=df, sets=sets, key_col="link")
    assert not overlap, f"Content overlap among the samples: {overlap}"

    # The samples evaluate models trained on TASTEset, so none of them may copy a TASTEset recipe.
    samples = df[np.concatenate(list(sets.values())).tolist()]
    matches = profiling.best_tasteset_matches(samples, io.read_frame(TASTESET_PATH))
    leaked = matches.filter(pl.col("score") >= profiling.COLLISION_THRESHOLD)
    assert leaked.is_empty(), f"Samples copying a TASTEset recipe: {leaked}"

    remainder = sampling.export_disjoint_samples(
        df=df, sets=sets, id_col="link", output_dir=io.SAMPLES_DIR, seed=SEED, version=VERSION
    )
    # The sets hold row positions, and "index" has gaps where rows were removed.
    remainder_positions = (
        df.with_row_index("position").join(remainder.select("index"), on="index")["position"].to_numpy()
    )
    overlap = validation.find_content_overlap(df=df, sets={**sets, "remainder": remainder_positions})
    assert not overlap, f"Content overlap between remainder and samples: {overlap}"

    # The remainder is the corpus of the final product, used to validate large-scale ranking.
    io.write_frame(remainder, io.CORPUS_DIR / f"recipes_final_product_seed{SEED}_{VERSION}.parquet")

    # Reserved IDs are persisted explicitly, so future training runs can check against them.
    reserved = df.join(remainder.select("index"), on="index", how="anti").select("index")
    io.write_frame(reserved, io.SAMPLES_DIR / f"reserved_excluded_indices_seed{SEED}_{VERSION}.json")

    print(f"Samples: {SAMPLE_SIZES}, corpus: {remainder.height} rows")


if __name__ == "__main__":
    main()
