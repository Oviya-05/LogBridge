import json
import random
from datetime import datetime, timedelta
from pathlib import Path

from schema import (
    CITIES,
    DATE_FORMAT,
    EXPECTED_DECISION,
    LOCATION_ALIASES,
    SCHEMA,
    Decision,
    ErrorType,
)

DATA_DIR = Path(__file__).parent / "data"


def _gen_clean_record(rid_num: int) -> dict:
    pickup = datetime(2026, 3, 1) + timedelta(days=random.randint(0, 30))
    delivery = pickup + timedelta(days=random.randint(1, 5))
    origin, dest = random.sample(CITIES, 2)

    return {
        "shipment_id": f"SHP-{rid_num:06d}",
        "customer_id": f"CUST-{random.randint(100, 999)}",
        "origin": origin,
        "destination": dest,
        "weight_kg": float(random.randint(10, 5000)),
        "volume_cbm": round(random.uniform(0.1, 50.0), 2),
        "quantity": random.randint(1, 100),
        "cargo_type": random.choice(SCHEMA["cargo_type"].allowed),
        "pickup_date": pickup.strftime(DATE_FORMAT),
        "delivery_date": delivery.strftime(DATE_FORMAT),
    }


def _corrupt_record(clean: dict, error_type: ErrorType) -> tuple[dict, str]:
    raw = dict(clean)
    note = f"Introduced error: {error_type.value}"

    if error_type == ErrorType.MISSING_FIELD:
        req_field = random.choice(["shipment_id", "origin", "weight_kg", "pickup_date"])
        del raw[req_field]
    elif error_type == ErrorType.DATE_FORMAT:
        d = datetime.strptime(raw["pickup_date"], DATE_FORMAT)
        raw["pickup_date"] = d.strftime("%d/%m/%Y")
    elif error_type == ErrorType.WEIGHT_AS_TEXT:
        raw["weight_kg"] = f"{raw['weight_kg']:,} kg"
    elif error_type == ErrorType.UNIT_MISMATCH:
        raw["weight_kg"] = f"{round(raw['weight_kg'] * 2.20462, 1)} lbs"
    elif error_type == ErrorType.OUT_OF_RANGE:
        raw["weight_kg"] = 9_000_000.0
    elif error_type == ErrorType.INVALID_ENUM:
        raw["cargo_type"] = raw["cargo_type"].capitalize() + " Goods"
    elif error_type == ErrorType.DATE_ORDER:
        p = datetime.strptime(raw["pickup_date"], DATE_FORMAT)
        raw["delivery_date"] = (p - timedelta(days=3)).strftime(DATE_FORMAT)
    elif error_type == ErrorType.AMBIGUOUS_DATE:
        raw["pickup_date"] = "05/03/2026"
    elif error_type == ErrorType.CITY_VARIANT:
        city = raw["origin"]
        raw["origin"] = random.choice(LOCATION_ALIASES[city]) if city in LOCATION_ALIASES else city.lower()

    return raw, note


def generate_dataset(tag: str, num_records: int = 100, noise_level: float = 0.3):
    DATA_DIR.mkdir(exist_ok=True)
    
    # Clean old files for this tag to prevent stale record leakage
    for old_file in DATA_DIR.glob(f"{tag}_*"):
        old_file.unlink()

    records, labels = [], []
    error_types = [e for e in ErrorType if e not in (ErrorType.NONE, ErrorType.DUPLICATE, ErrorType.MULTIPLE)]

    for i in range(1, num_records + 1):
        clean = _gen_clean_record(i)
        rid = f"R{i:04d}"

        if random.random() < noise_level:
            err = random.choice(error_types)
            expected = EXPECTED_DECISION[err]
        else:
            err = ErrorType.NONE
            expected = Decision.ACCEPT

        raw, note = _corrupt_record(clean, err)
        raw["_rid"] = rid

        records.append(raw)
        labels.append({
            "record_id": rid,
            "clean": clean,
            "error_type": err.value,
            "expected_decision": expected.value,
            "note": note,
        })

    with open(DATA_DIR / f"{tag}_client_a.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    with open(DATA_DIR / f"{tag}_labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)


if __name__ == "__main__":
    generate_dataset("noise10", num_records=100, noise_level=0.10)
    generate_dataset("noise30", num_records=100, noise_level=0.30)
    generate_dataset("noise50", num_records=100, noise_level=0.50)