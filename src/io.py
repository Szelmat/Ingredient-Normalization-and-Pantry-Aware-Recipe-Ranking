import hashlib
import io
import json
from pathlib import Path

import polars as pl

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
CORPUS_DIR = DATA_DIR / "corpus"
SAMPLES_DIR = DATA_DIR / "samples"
MANIFEST_PATH = DATA_DIR / "MANIFEST.json"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
TABLES_DIR = ROOT_DIR / "reports" / "tables"


class ChecksumError(Exception):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, str]:
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text())


def _save_manifest(manifest: dict[str, str], manifest_path: Path) -> None:
    manifest_path.write_text(
        json.dumps(dict(sorted(manifest.items())), indent=2) + "\n"
    )


def _manifest_key(path: Path, manifest_path: Path) -> str:
    return path.resolve().relative_to(manifest_path.parent.resolve()).as_posix()


def verify(path: Path, manifest_path: Path = MANIFEST_PATH) -> None:
    """Raises ChecksumError unless the file is in the manifest with a matching hash."""
    key = _manifest_key(path, manifest_path)
    expected = load_manifest(manifest_path).get(key)
    if expected is None:
        raise ChecksumError(f"{key} is not in {manifest_path.name}")
    actual = sha256(path)
    if actual != expected:
        raise ChecksumError(f"{key} has hash {actual}, manifest expects {expected}")


def read_frame(path: Path, manifest_path: Path = MANIFEST_PATH) -> pl.DataFrame:
    """Loads a frozen .csv, .json or .parquet file after verifying its hash."""
    verify(path, manifest_path)
    readers = {".csv": pl.read_csv, ".json": pl.read_json, ".parquet": pl.read_parquet}
    if path.suffix not in readers:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return readers[path.suffix](path)


def _serialize(df: pl.DataFrame, path: Path) -> bytes:
    buffer = io.BytesIO()
    if path.suffix == ".json":
        df.write_json(buffer)
    elif path.suffix == ".parquet":
        df.write_parquet(buffer, compression="zstd")
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return buffer.getvalue()


def write_frame(
    df: pl.DataFrame, path: Path, manifest_path: Path = MANIFEST_PATH
) -> None:
    """
    Writes the dataframe to a .json or .parquet file and records its hash in the manifest.

    A frozen file is never overwritten: if the existing file or manifest entry has a
    different hash, a FileExistsError is raised.
    """
    data = _serialize(df, path)
    digest = hashlib.sha256(data).hexdigest()
    key = _manifest_key(path, manifest_path)
    manifest = load_manifest(manifest_path)

    recorded = manifest.get(key)
    if recorded is not None and recorded != digest:
        raise FileExistsError(
            f"{key} is frozen with a different hash, bump the version instead"
        )
    if path.exists() and sha256(path) != digest:
        raise FileExistsError(
            f"{key} already exists with different content, bump the version instead"
        )

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if recorded is None:
        manifest[key] = digest
        _save_manifest(manifest, manifest_path)


def write_tex_table(
    df: pl.DataFrame, path: Path, decimal_comma: bool = True, caption: str = ""
) -> None:
    """Writes the dataframe as a booktabs tabular, numbers right-aligned."""

    def fmt(value) -> str:
        text = str(value).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
        return (
            text.replace(".", ",")
            if decimal_comma and isinstance(value, float)
            else text
        )

    align = "".join("r" if dtype.is_numeric() else "l" for dtype in df.dtypes)
    rows = [" & ".join(fmt(v) for v in row) + r" \\" for row in df.iter_rows()]
    lines = [
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(fmt(c) for c in df.columns) + r" \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


_TEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_",
    "^": r"\^{}",
    "~": r"\textasciitilde{}",
}

# Monospace cells have no spaces to break at, so long ones (regexes) may break after these.
_TEXTTT_BREAKS = "|)]"


def _tex_escape(text: str) -> str:
    return "".join(_TEX_ESCAPES.get(ch, ch) for ch in text)


def _texttt(text: str) -> str:
    # No break before a quantifier, so that "(?:es)?" is not split into "(?:es)" and "?".
    escaped = "".join(
        _tex_escape(ch)
        + (r"\allowbreak{}" if ch in _TEXTTT_BREAKS and nxt not in "?*+{" else "")
        for ch, nxt in zip(text, text[1:] + " ")
    )
    return rf"\texttt{{{escaped}}}"


def write_tex_longtable(
    df: pl.DataFrame,
    path: Path,
    decimal_comma: bool = True,
    caption: str = "",
    label: str = "",
    align: str | None = None,
    monospace: tuple[str, ...] = (),
) -> None:
    """
    Writes the dataframe as a booktabs longtable that repeats its header on every page.

    align overrides the column spec (default: numbers right, text left), e.g. a p{} column for long text.
    The monospace columns are set in \\texttt with break points, for regexes and other code.
    """

    def fmt(value, monospace_col: bool) -> str:
        if monospace_col:
            return _texttt(str(value))
        text = _tex_escape(str(value))
        return (
            text.replace(".", ",")
            if decimal_comma and isinstance(value, float)
            else text
        )

    if align is None:
        align = "".join("r" if dtype.is_numeric() else "l" for dtype in df.dtypes)
    is_mono = [c in monospace for c in df.columns]
    header = [
        r"\toprule",
        " & ".join(_tex_escape(c) for c in df.columns) + r" \\",
        r"\midrule",
    ]
    rows = [
        " & ".join(fmt(v, m) for v, m in zip(row, is_mono)) + r" \\"
        for row in df.iter_rows()
    ]
    first_head = []
    if caption:
        first_head.append(
            rf"\caption{{{caption}}}" + (rf"\label{{{label}}}" if label else "") + r" \\"
        )
    lines = [
        rf"\begin{{longtable}}{{{align}}}",
        *first_head,
        *header,
        r"\endfirsthead",
        *header,
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
        *rows,
        r"\end{longtable}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
