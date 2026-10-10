import sys
from pathlib import Path

import numpy as np
import polars as pl

# Add project root (parent of tests/) to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import sampling


def test_sample_disjoint_sets_no_overlap():
    sets = sampling.sample_disjoint_sets(
        n_total=1000, named_sizes={"a": 100, "b": 100}, seed=1
    )
    assert set(sets["a"]) & set(sets["b"]) == set()


def test_sample_disjoint_sets_reproducible():
    s1 = sampling.sample_disjoint_sets(1000, {"a": 1000}, seed=1)
    s2 = sampling.sample_disjoint_sets(1000, {"a": 1000}, seed=1)
    assert (s1["a"] == s2["a"]).all()


def test_export_disjoint_samples_partitions_correctly(tmp_path):
    df = pl.DataFrame(
        {
            "index": range(20),
            "link": [f"https://www.recipes.com/{i}" for i in range(20)],
        }
    )
    sets = {"a": np.array([0, 1, 2]), "b": np.array([3, 4, 5])}
    remainder = sampling.export_disjoint_samples(
        df, sets, "link", tmp_path, seed=1, manifest_path=tmp_path / "MANIFEST.json"
    )
    assert remainder.height == 14
    assert set(remainder["link"]) & (set(sets["a"]) | set(sets["b"])) == set()
