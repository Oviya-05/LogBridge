"""
Block 5: Tier 1 rule checker (fast, free, deterministic).
"""
from dataclasses import dataclass, field
from typing import Optional

from mapper import values
from schema import SCHEMA, Decision

CONF_THRESHOLD = 0.8


@dataclass
class Tier1Result:
    record_id: str
    status: str                       # "decided" or "escalate"
    decision: Optional[Decision]      # None when escalated
    reasons: list = field(default_factory=list)
    weak_fields: list = field(default_factory=list)
    values: dict = field(default_factory=dict)   # parsed values (the proposed fix)


def _range_problems(vals: dict) -> list:
    out = []
    for name, spec in SCHEMA.items():
        v = vals.get(name)
        if v is None or spec.type not in ("float", "int"):
            continue
        if (spec.min is not None and v < spec.min) or (spec.max is not None and v > spec.max):
            out.append(f"{name}={v:,} outside valid range [{spec.min:,}, {spec.max:,}]")
    return out


class Tier1Checker:
    def __init__(self, threshold: float = CONF_THRESHOLD):
        self.threshold = threshold
        self.seen: set = set()

    def reset(self):
        self.seen.clear()

    def _decided(self, rid, decision, reasons, vals):
        return Tier1Result(rid, "decided", decision, reasons, [], vals)

    def check(self, mapped: dict) -> Tier1Result:
        rid, fields, vals = mapped["record_id"], mapped["fields"], values(mapped)

        # 1. Missing required fields
        missing = [k for k, f in fields.items() if SCHEMA[k].required and not f["present"]]
        if missing:
            return self._decided(
                rid, Decision.REJECT,
                [f"missing required field(s): {', '.join(missing)}"], vals
            )

        # 2. Duplicate shipment ID
        sid = vals["shipment_id"]
        if sid in self.seen:
            return self._decided(rid, Decision.REJECT, [f"duplicate shipment_id {sid}"], vals)
        self.seen.add(sid)

        # Range & chronological consistency checks (passed as context if escalated)
        problems = _range_problems(vals)
        pickup, delivery = vals.get("pickup_date"), vals.get("delivery_date")
        if pickup and delivery and delivery < pickup:
            problems.append(f"delivery_date {delivery} is before pickup_date {pickup}")

        # 3. Uncertain field below confidence threshold tau -> escalate to Tier 2
        weak = [k for k, f in fields.items() if f["confidence"] < self.threshold]
        if weak:
            reasons = [f"{k}: {fields[k]['note']} (confidence {fields[k]['confidence']})" for k in weak]
            reasons += [f"also noticed: {p}" for p in problems]
            return Tier1Result(rid, "escalate", None, reasons, weak, vals)

        # 4. Confident values, but invalid or inconsistent -> human review (flag)
        if problems:
            return self._decided(rid, Decision.FLAG, problems, vals)

        # 5. Confident: fix cosmetic issues or accept as-is
        fixes = [f"{k}: {f['note']}" for k, f in fields.items() if f["present"] and f["note"]]
        if fixes:
            return self._decided(rid, Decision.AUTO_FIX, fixes, vals)
        return self._decided(rid, Decision.ACCEPT, [], vals)


def rules_only_decision(res: Tier1Result) -> Decision:
    """Baseline: whatever Tier 1 cannot decide goes to a human."""
    return res.decision if res.status == "decided" else Decision.FLAG