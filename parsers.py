import csv
import json
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"


def _is_blank(v) -> bool:
    return v is None or (isinstance(v, str) and v.strip() == "")


def _envelope(row: dict, source_type: str, source: str, n: int) -> dict:
    row = {str(k).strip(): v for k, v in row.items()}
    rid = row.pop("_rid", None) or f"R{n:04d}"
    raw = {k: v for k, v in row.items() if not _is_blank(v)}
    return {"record_id": rid, "source_type": source_type, "source": source, "raw": raw}


def parse_json(path) -> list[dict]:
    path = Path(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(rows, dict):
        rows = [rows]
    return [_envelope(r, "json", path.stem, i) for i, r in enumerate(rows, 1)]


def parse_csv(path) -> list[dict]:
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [_envelope(r, "csv", path.stem, i) for i, r in enumerate(rows, 1)]


def parse_file(path) -> list[dict]:
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        return parse_json(path)
    if suffix == ".csv":
        return parse_csv(path)
    raise ValueError(f"Unsupported format: {suffix}")


def load_dataset(tag: str, data_dir: Path = DATA_DIR) -> list[dict]:
    files = sorted(
        p for p in Path(data_dir).glob(f"{tag}_client_*")
        if p.suffix.lower() in (".json", ".csv")
    )
    if not files:
        raise FileNotFoundError(f"No files for '{tag}' in {data_dir}.")
    records = [r for p in files for r in parse_file(p)]
    return sorted(records, key=lambda r: r["record_id"])


def load_labels(tag: str, data_dir: Path = DATA_DIR) -> dict:
    labels = json.loads((Path(data_dir) / f"{tag}_labels.json").read_text(encoding="utf-8"))
    return {l["record_id"]: l for l in labels}