import numpy as np
import polars as pl


def find_content_overlap(
    df: pl.DataFrame, sets: dict[str, np.ndarray], key_col="link"
) -> set:
    """
    Finds overlaps in the dataframe based on sampled IDs

    Uses the selected key column in the provided polars dataframe
    and collects overlapping entries from all members in ``sets``.
    """

    seen = set()
    overlaps = set()

    for idx in sets.values():
        current_keys = set(df[idx][key_col])
        overlaps.update(seen & current_keys)
        seen.update(current_keys)

    return overlaps
