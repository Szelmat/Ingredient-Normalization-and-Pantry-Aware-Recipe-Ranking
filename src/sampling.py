from pathlib import Path

import numpy as np
import polars as pl

from src import io


def sample_disjoint_sets(
    n_total, named_sizes: dict[str, int], seed: int
) -> dict[str, np.ndarray]:
    """
    Selects random, disjointed index sets without collision.

    No collisions are guaranteed by selecting the indices based on
    one, atomic selection without replacement.
    """

    total_samples = sum(named_sizes.values())
    if total_samples > n_total:
        raise ValueError(
            f"Samples requested ({total_samples}) > corpus size ({n_total})"
        )

    rng = np.random.default_rng(seed=seed)
    pooled_sample_indices = rng.choice(n_total, size=total_samples, replace=False)

    sets = {}
    start_index = 0
    for name, size in named_sizes.items():
        sets[name] = pooled_sample_indices[start_index : start_index + size]
        start_index += size

    all_indices = np.concatenate(list(sets.values()))
    assert len(all_indices) == len(set(all_indices.tolist())), (
        "Error: Index collision in the sample"
    )

    return sets


def export_disjoint_samples(
    df: pl.DataFrame,
    sets: dict[str, np.ndarray],
    id_col: str,
    output_dir: Path,
    seed: int,
    version: str = "v1",
    manifest_path: Path = io.MANIFEST_PATH,
) -> pl.DataFrame:
    """
    Writes each named sample to its own JSONL file and returns the remainder
    of the dataframe.
    """
    all_sampled_ids = []
    for name, idx in sets.items():
        subset = df[idx.tolist()]
        io.write_frame(subset, output_dir / f"{name}_sample_seed{seed}_{version}.json", manifest_path)
        all_sampled_ids.append(subset[id_col])

    sampled_id_col = pl.concat(all_sampled_ids).to_frame(id_col)
    remainder = df.join(sampled_id_col, on=id_col, how="anti")

    # Checking to see that remainder + all samples exactly partition the original dataset
    total_sampled = sum(len(idx) for idx in sets.values())
    assert remainder.height + total_sampled == df.height, (
        "Sampling and remainder do not partition the original dataset exactly"
    )

    return remainder
