"""
Block 4: Mapper + confidence scorer.

Takes a parsed record (client column names, messy values) and maps it onto the
standard schema. For every standard field it records:

    value       best-effort parsed value (None if it could not be parsed)
    raw         the value exactly as the client sent it
    confidence  0.0 - 1.0  = min(header confidence, value confidence)
    note        what had to be done to the value (empty if nothing)

The mapper does NOT decide anything (accept / fix / flag / reject). It only
parses and scores. The decisions belong to Tier 1 (Block 5) and Tier 2 (Block 6).

Confidence guide (used later to set the Tier 1 threshold):
    1.00  clean typed value, exact header
    0.95  clean value, known alias header
    0.85  date in a named-month format ("12-Mar-2026")
    0.80  value needed cleaning but meaning is certain ("1,250.5 kg", "FRAGILE ", "DXB")
    0.70  extra words dropped ("General cargo")
    0.60  fuzzy header match
    0.55  typo matched by fuzzy search ("generl", "Dubia")
    0.50  ambiguous date (05/03/2026 could be 5 Mar or 3 May)
    0.40  unit is lbs, converted to kg
    0.00  missing required field, or value could not be parsed

Run:  python mapper.py     (self-test against the generator's labels)
"""
import difflib
import re
from datetime import datetime

from schema import SCHEMA, DATE_FORMAT, CITIES, LOCATION_KEYS, alias_lookup, norm_loc

_ALIASES = alias_lookup()
_ALIAS_KEYS = list(_ALIASES.keys())

LB_PER_KG = 2.20462
_NUM = re.compile(r"^\s*(-?[\d,]*\.?\d+)\s*([a-zA-Z0-9]*)\s*$")
_KG_UNITS = {"", "kg", "kgs", "kilogram", "kilograms"}
_LB_UNITS = {"lb", "lbs", "pound", "pounds"}
_DATE_FORMATS = [("%d/%m/%Y", True), ("%m/%d/%Y", True), ("%d.%m.%Y", True), ("%d-%b-%Y", False)]


# ---------------------------------------------------------------------------
# Header matching
# ---------------------------------------------------------------------------
def _norm_header(h: str) -> str:
    return re.sub(r"[\s\-]+", "_", str(h).strip().lower())


def match_column(col: str):
    """Return (standard_field | None, confidence, how)."""
    key = _norm_header(col)
    if key in SCHEMA:
        return key, 1.0, "exact"
    if key in _ALIASES:
        return _ALIASES[key], 0.95, "alias"
    close = difflib.get_close_matches(key, _ALIAS_KEYS, n=1, cutoff=0.8)
    if close:
        return _ALIASES[close[0]], 0.6, f"fuzzy header (~'{close[0]}')"
    return None, 0.0, "unmapped"


# ---------------------------------------------------------------------------
# Value parsers: each returns (parsed_value, confidence, note)
# ---------------------------------------------------------------------------
def _parse_number(v, kind: str, field_name: str):
    if isinstance(v, bool):
        return None, 0.0, "boolean is not a number"
    if isinstance(v, (int, float)):
        x = float(v)
        if kind == "int":
            return (int(x), 1.0, "") if x.is_integer() else (None, 0.0, "not an integer")
        return x, 1.0, ""

    m = _NUM.match(str(v))
    if not m:
        return None, 0.0, f"not numeric: '{v}'"
    num_s, unit = m.group(1), m.group(2).lower()
    try:
        x = float(num_s.replace(",", ""))
    except ValueError:
        return None, 0.0, f"not numeric: '{v}'"

    conf, notes = 1.0, []
    if "," in num_s:
        conf = min(conf, 0.8)
        notes.append("thousands separator removed")

    if field_name == "weight_kg":
        if unit in _LB_UNITS:
            return round(x / LB_PER_KG, 1), 0.4, f"unit is {unit}, converted to kg"
        if unit not in _KG_UNITS:
            return None, 0.0, f"unknown weight unit '{unit}'"
        if unit:
            conf = min(conf, 0.8)
            notes.append("unit text removed")
    elif unit:
        conf = min(conf, 0.6)
        notes.append(f"unexpected unit '{unit}' ignored")

    if kind == "int":
        if not x.is_integer():
            return None, 0.0, "not an integer"
        x = int(x)
    return x, conf, "; ".join(notes)


def _parse_date(v):
    s = str(v).strip()
    try:
        return datetime.strptime(s, DATE_FORMAT).strftime(DATE_FORMAT), 1.0, ""
    except ValueError:
        pass
    for fmt, numeric in _DATE_FORMATS:
        try:
            d = datetime.strptime(s, fmt)
        except ValueError:
            continue
        if numeric and d.day <= 12:          # day/month could be swapped
            return d.strftime(DATE_FORMAT), 0.5, f"ambiguous date '{s}' (day/month order unclear)"
        return d.strftime(DATE_FORMAT), (0.8 if numeric else 0.85), f"date reformatted from '{s}'"
    return None, 0.0, f"unrecognised date '{s}'"


def _parse_enum(v, allowed: list):
    s = str(v)
    if s in allowed:
        return s, 1.0, ""
    norm = re.sub(r"[^a-z]", "", s.lower())
    if norm in allowed:
        return norm, 0.8, f"case/spacing normalised from '{s}'"
    for a in allowed:
        if norm.startswith(a):
            return a, 0.7, f"extra words dropped from '{s}'"
    close = difflib.get_close_matches(norm, allowed, n=1, cutoff=0.75)
    if close:
        return close[0], 0.55, f"possible typo '{s}' -> '{close[0]}'"
    return None, 0.0, f"unrecognised value '{s}'"


def _parse_location(v):
    s = str(v).strip()
    if s in CITIES:
        return s, 1.0, ""
    n = norm_loc(s)
    if n in LOCATION_KEYS:
        canon = LOCATION_KEYS[n]
        if n == norm_loc(canon):
            return canon, 0.8, f"case/spacing normalised from '{s}'"
        return canon, 0.8, f"alias '{s}' -> '{canon}'"
    close = difflib.get_close_matches(n, list(LOCATION_KEYS), n=1, cutoff=0.75)
    if close:
        return LOCATION_KEYS[close[0]], 0.55, f"possible typo '{s}' -> '{LOCATION_KEYS[close[0]]}'"
    return s, 0.6, f"location '{s}' not in master list"


def parse_value(v, spec):
    if spec.type == "str":
        s = str(v).strip()
        return (s, 1.0, "") if s else (None, 0.0, "empty")
    if spec.type in ("float", "int"):
        return _parse_number(v, spec.type, spec.name)
    if spec.type == "date":
        return _parse_date(v)
    if spec.type == "enum":
        return _parse_enum(v, spec.allowed)
    if spec.type == "location":
        return _parse_location(v)
    return v, 1.0, ""


# ---------------------------------------------------------------------------
# Record mapping
# ---------------------------------------------------------------------------
def map_record(rec: dict) -> dict:
    fields, unmapped = {}, {}

    for col, val in rec["raw"].items():
        std, name_conf, how = match_column(col)
        if std is None:
            unmapped[col] = val
            continue
        parsed, val_conf, note = parse_value(val, SCHEMA[std])
        notes = []
        if how.startswith("fuzzy"):
            notes.append(how)
        if note:
            notes.append(note)
        entry = {
            "value": parsed, "raw": val, "present": True, "column": col,
            "confidence": round(min(name_conf, val_conf), 2),
            "note": "; ".join(notes),
        }
        # if two columns map to one field, keep the more confident one
        if std not in fields or entry["confidence"] > fields[std]["confidence"]:
            fields[std] = entry

    for name, spec in SCHEMA.items():
        if name not in fields:
            fields[name] = {
                "value": None, "raw": None, "present": False, "column": None,
                "confidence": 0.0 if spec.required else 1.0,
                "note": "missing required field" if spec.required else "optional, not provided",
            }

    return {
        "record_id": rec["record_id"],
        "source_type": rec["source_type"],
        "source": rec["source"],
        "fields": fields,
        "unmapped": unmapped,
        "record_confidence": min(f["confidence"] for f in fields.values()),
    }


def values(mapped: dict) -> dict:
    """Just the standard-field values, e.g. for range checks."""
    return {k: f["value"] for k, f in mapped["fields"].items()}


def weak_fields(mapped: dict, threshold: float) -> list[str]:
    """Names of fields whose confidence is below the threshold."""
    return [k for k, f in mapped["fields"].items() if f["confidence"] < threshold]


# ---------------------------------------------------------------------------
# Self-test against ground-truth labels
# ---------------------------------------------------------------------------
def _same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) < 1e-6
        except (TypeError, ValueError):
            return False
    return a == b


if __name__ == "__main__":
    from collections import defaultdict
    from parsers import load_dataset, load_labels

    tag = "noise30"
    labels = load_labels(tag)
    stats = defaultdict(lambda: {"n": 0, "exact": 0, "conf_sum": 0.0, "below_08": 0, "unmapped": 0})

    for rec in load_dataset(tag):
        m = map_record(rec)
        lab = labels[m["record_id"]]
        s = stats[lab["error_type"]]
        s["n"] += 1
        s["conf_sum"] += m["record_confidence"]
        s["below_08"] += m["record_confidence"] < 0.8
        s["unmapped"] += bool(m["unmapped"])
        clean = lab["clean"]
        ok = all(_same(m["fields"][k]["value"], v) for k, v in clean.items() if v is not None)
        s["exact"] += ok

    print(f"Mapper self-test on {tag}\n")
    print(f"{'error type':16s} {'n':>4s} {'values = clean':>15s} {'mean conf':>10s} {'conf < 0.8':>11s}")
    for et, s in sorted(stats.items()):
        print(f"{et:16s} {s['n']:4d} {s['exact']:>9d}/{s['n']:<5d} "
              f"{s['conf_sum'] / s['n']:10.2f} {s['below_08']:>6d}/{s['n']:<4d}")
    print("\nunmapped columns across dataset:", sum(s["unmapped"] for s in stats.values()))