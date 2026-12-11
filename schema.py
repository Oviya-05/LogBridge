"""
Block 1: Standard (canonical) schema for LogBridge.

Every client record, whatever format it arrives in, is mapped onto these fields.
This file is the single source of truth used by the data generator, mapper,
Tier 1 rule checker, LLM step and evaluator.

v2: added location master list + aliases, three harder error types
    (ambiguous_date, city_variant, multiple) and a decision severity order.
"""
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Shared enums (used by the generator for labels and by the evaluator)
# ---------------------------------------------------------------------------
class Decision(str, Enum):
    ACCEPT = "accept"        # record is clean, pass through untouched
    AUTO_FIX = "auto_fix"    # error is safely correctable without a human
    FLAG = "flag"            # ambiguous, needs a human to check
    REJECT = "reject"        # unusable, send back to the client


# Used to pick the "worst" expected decision when a record has several errors.
SEVERITY = {Decision.ACCEPT: 0, Decision.AUTO_FIX: 1, Decision.FLAG: 2, Decision.REJECT: 3}


class ErrorType(str, Enum):
    NONE = "none"
    MISSING_FIELD = "missing_field"
    DATE_FORMAT = "date_format"
    WEIGHT_AS_TEXT = "weight_as_text"
    UNIT_MISMATCH = "unit_mismatch"
    OUT_OF_RANGE = "out_of_range"
    DUPLICATE = "duplicate"
    INVALID_ENUM = "invalid_enum"
    DATE_ORDER = "date_order"
    AMBIGUOUS_DATE = "ambiguous_date"   # 05/03/2026: 5 Mar or 3 May? (delivery date reveals it)
    CITY_VARIANT = "city_variant"       # "DXB" or "Dubia" instead of "Dubai"
    MULTIPLE = "multiple"               # two different errors in one record


# Ground-truth decision for each single error type. For MULTIPLE the generator
# takes the most severe decision among its two components.
EXPECTED_DECISION = {
    ErrorType.NONE: Decision.ACCEPT,
    ErrorType.DATE_FORMAT: Decision.AUTO_FIX,      # 25/03/2026 -> 2026-03-25
    ErrorType.WEIGHT_AS_TEXT: Decision.AUTO_FIX,   # "1,250 kg" -> 1250.0
    ErrorType.UNIT_MISMATCH: Decision.FLAG,        # lb vs kg is ambiguous
    ErrorType.MISSING_FIELD: Decision.REJECT,      # required field absent
    ErrorType.OUT_OF_RANGE: Decision.FLAG,         # weight 9,000,000 kg?
    ErrorType.DUPLICATE: Decision.REJECT,          # same shipment_id twice
    ErrorType.INVALID_ENUM: Decision.AUTO_FIX,     # "Perishible" -> perishable
    ErrorType.DATE_ORDER: Decision.FLAG,           # delivery before pickup
    ErrorType.AMBIGUOUS_DATE: Decision.AUTO_FIX,   # resolvable: delivery date shows the order
    ErrorType.CITY_VARIANT: Decision.AUTO_FIX,     # "DXB"/"Dubia" -> Dubai
}


# ---------------------------------------------------------------------------
# Location master list
# ---------------------------------------------------------------------------
CITIES = ["Dubai", "Abu Dhabi", "Sharjah", "Jebel Ali", "Riyadh", "Jeddah",
          "Mumbai", "Chennai", "Delhi", "Karachi", "Muscat", "Doha"]

LOCATION_ALIASES = {
    "Dubai": ["DXB"], "Abu Dhabi": ["AUH", "Abu-Dhabi"], "Sharjah": ["SHJ"],
    "Jebel Ali": ["Jebel Ali Port", "JEA"], "Riyadh": ["RUH"], "Jeddah": ["JED"],
    "Mumbai": ["BOM", "Bombay"], "Chennai": ["MAA", "Madras"],
    "Delhi": ["DEL", "New Delhi"], "Karachi": ["KHI"], "Muscat": ["MCT"], "Doha": ["DOH"],
}


def norm_loc(s: str) -> str:
    """Lowercase, punctuation -> single spaces. 'Abu-Dhabi ' -> 'abu dhabi'."""
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


# normalised name / alias -> canonical city
LOCATION_KEYS = {norm_loc(c): c for c in CITIES}
for _city, _aliases in LOCATION_ALIASES.items():
    for _a in _aliases:
        LOCATION_KEYS[norm_loc(_a)] = _city


# ---------------------------------------------------------------------------
# Field specification
# ---------------------------------------------------------------------------
@dataclass
class FieldSpec:
    name: str
    type: str                                   # "str","float","int","date","enum","location"
    required: bool = True
    min: Optional[float] = None                 # for float / int
    max: Optional[float] = None
    allowed: Optional[list] = None              # for enum
    # Column names clients commonly use for this field (used by the mapper, Block 4)
    aliases: list = field(default_factory=list)
    description: str = ""


SCHEMA: dict[str, FieldSpec] = {
    "shipment_id": FieldSpec(
        "shipment_id", "str", required=True,
        aliases=["shipment_id", "shipment_no", "ref", "reference", "consignment_id", "id"],
        description="Unique shipment reference, e.g. SHP-000123",
    ),
    "customer_id": FieldSpec(
        "customer_id", "str", required=True,
        aliases=["customer_id", "client_id", "cust_id", "customer", "account"],
        description="Client account identifier",
    ),
    "origin": FieldSpec(
        "origin", "location", required=True,
        aliases=["origin", "from", "pickup_location", "source", "origin_city"],
        description="Pickup city/location",
    ),
    "destination": FieldSpec(
        "destination", "location", required=True,
        aliases=["destination", "to", "dropoff_location", "dest", "destination_city"],
        description="Delivery city/location",
    ),
    "weight_kg": FieldSpec(
        "weight_kg", "float", required=True, min=0.1, max=50000,
        aliases=["weight_kg", "weight", "wt", "gross_weight", "total_weight"],
        description="Gross weight in kilograms",
    ),
    "volume_cbm": FieldSpec(
        "volume_cbm", "float", required=False, min=0.01, max=200,
        aliases=["volume_cbm", "volume", "cbm", "vol"],
        description="Volume in cubic metres",
    ),
    "quantity": FieldSpec(
        "quantity", "int", required=True, min=1, max=100000,
        aliases=["quantity", "qty", "units", "pieces", "no_of_packages"],
        description="Number of packages/units",
    ),
    "cargo_type": FieldSpec(
        "cargo_type", "enum", required=True,
        allowed=["general", "perishable", "hazardous", "fragile"],
        aliases=["cargo_type", "type", "goods_type", "category", "cargo"],
        description="Cargo category",
    ),
    "pickup_date": FieldSpec(
        "pickup_date", "date", required=True,
        aliases=["pickup_date", "collection_date", "ship_date", "date_from", "pickup"],
        description="Pickup date, stored as YYYY-MM-DD",
    ),
    "delivery_date": FieldSpec(
        "delivery_date", "date", required=False,
        aliases=["delivery_date", "eta", "due_date", "date_to", "delivery"],
        description="Expected delivery date, stored as YYYY-MM-DD",
    ),
}

REQUIRED_FIELDS = [n for n, f in SCHEMA.items() if f.required]
OPTIONAL_FIELDS = [n for n, f in SCHEMA.items() if not f.required]
FIELD_NAMES = list(SCHEMA.keys())

DATE_FORMAT = "%Y-%m-%d"


def alias_lookup() -> dict[str, str]:
    """Reverse map: lowercase client column name -> standard field name."""
    out: dict[str, str] = {}
    for name, spec in SCHEMA.items():
        for a in spec.aliases:
            out[a.lower()] = name
    return out


if __name__ == "__main__":
    print(f"{len(SCHEMA)} fields | {len(REQUIRED_FIELDS)} required | "
          f"{len(OPTIONAL_FIELDS)} optional")
    print("Required:", REQUIRED_FIELDS)
    print("Optional:", OPTIONAL_FIELDS)
    print("Aliases known:", len(alias_lookup()), "| location keys:", len(LOCATION_KEYS))
    print("\nError type -> expected decision:")
    for e in ErrorType:
        d = EXPECTED_DECISION.get(e)
        print(f"  {e.value:16s} -> {d.value if d else '(most severe of its two parts)'}")