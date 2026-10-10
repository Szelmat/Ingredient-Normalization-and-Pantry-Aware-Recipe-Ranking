"""interim -> samples + corpus. Run once from the project root: python -m scripts.sample"""

from src import io, sampling, validation
from scripts.clean import CLEAN_PATH

SEED = 1
VERSION = "v2"
SAMPLE_SIZES = {"extraction": 100, "ranking": 100}


def main() -> None:
    df = io.read_frame(CLEAN_PATH)

    sets = sampling.sample_disjoint_sets(n_total=df.height, named_sizes=SAMPLE_SIZES, seed=SEED)
    overlap = validation.find_content_overlap(df=df, sets=sets, key_col="link")
    assert not overlap, f"Content overlap among the samples: {overlap}"

    remainder = sampling.export_disjoint_samples(
        df=df, sets=sets, id_col="link", output_dir=io.SAMPLES_DIR, seed=SEED, version=VERSION
    )
    overlap = validation.find_content_overlap(df=df, sets={**sets, "remainder": remainder["index"].to_numpy()})
    assert not overlap, f"Content overlap between remainder and samples: {overlap}"

    # The remainder is the corpus of the final product, used to validate large-scale ranking.
    io.write_frame(remainder, io.CORPUS_DIR / f"recipes_final_product_seed{SEED}_{VERSION}.parquet")

    # Reserved IDs are persisted explicitly, so future training runs can check against them.
    reserved = df.join(remainder.select("index"), on="index", how="anti").select("index")
    io.write_frame(reserved, io.SAMPLES_DIR / f"reserved_excluded_indices_seed{SEED}_{VERSION}.json")

    print(f"Samples: {SAMPLE_SIZES}, corpus: {remainder.height} rows")


if __name__ == "__main__":
    main()
