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
PREDICTIONS_DIR = DATA_DIR / "predictions"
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


def read_frame(
    path: Path, manifest_path: Path = MANIFEST_PATH, columns: list[str] | None = None
) -> pl.DataFrame:
    """Loads a frozen .csv, .json or .parquet file after verifying its hash.
    columns loads only those columns, which saves memory on the 2 GB corpus."""
    verify(path, manifest_path)
    if path.suffix == ".csv":
        return pl.read_csv(path, columns=columns)
    if path.suffix == ".parquet":
        return pl.read_parquet(path, columns=columns)
    if path.suffix == ".json":
        df = pl.read_json(path)
        return df.select(columns) if columns else df
    raise ValueError(f"Unsupported file type: {path.suffix}")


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
    df: pl.DataFrame,
    path: Path,
    decimal_comma: bool = True,
    caption: str = "",
    thousands_sep: bool = True,
    align: str | None = None,
    label: str = "",
    note: str = "",
    full_width: bool = False,
) -> None:
    """Writes the dataframe as a booktabs tabular, numbers right-aligned, missing values as "--".
    align overrides the column spec, e.g. a p{} column for long text. With a caption the tabular is put in a
    table environment with the caption, label and a note below it; caption, label and note are LaTeX as is.
    full_width makes it a tabularx over the text width, where the number columns share the width and their
    headers wrap; it needs \\usepackage{tabularx}."""

    def fmt(value) -> str:
        if value is None:
            return "--"
        if thousands_sep and isinstance(value, int):
            return f"{value:,}".replace(",", r"\,")
        text = str(value).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
        return (
            text.replace(".", ",")
            if decimal_comma and isinstance(value, float)
            else text
        )

    if align is None and full_width:
        columns = "".join(r">{\raggedleft\arraybackslash}X" if dtype.is_numeric() else "l" for dtype in df.dtypes)
        align = f"@{{}}{columns}@{{}}"
    elif align is None:
        align = "".join("r" if dtype.is_numeric() else "l" for dtype in df.dtypes)
    environment = "tabularx" if full_width else "tabular"
    width = r"{\textwidth}" if full_width else ""
    rows = [" & ".join(fmt(v) for v in row) + r" \\" for row in df.iter_rows()]
    lines = [
        rf"\begin{{{environment}}}{width}{{{align}}}",
        r"\toprule",
        " & ".join(fmt(c) for c in df.columns) + r" \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        rf"\end{{{environment}}}",
    ]
    if caption:
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{{caption}}}",
            *([rf"\label{{{label}}}"] if label else []),
            *lines,
            *([r"\par\smallskip", rf"{{\footnotesize {note}\par}}"] if note else []),
            r"\end{table}",
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
