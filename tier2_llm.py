"""
Block 6: Tier 2 LLM semantic resolver via Groq LPU inference API.
"""
import json
import os
import time
from typing import Optional
from groq import Groq
from pydantic import BaseModel, Field
from schema import Decision, SCHEMA, CITIES, LOCATION_ALIASES


class FixedFields(BaseModel):
    shipment_id: Optional[str] = None
    customer_id: Optional[str] = None
    origin: Optional[str] = None
    destination: Optional[str] = None
    weight_kg: Optional[float] = None
    volume_cbm: Optional[float] = None
    quantity: Optional[int] = None
    cargo_type: Optional[str] = None
    pickup_date: Optional[str] = None
    delivery_date: Optional[str] = None


class ResolutionOutput(BaseModel):
    decision: str = Field(
        description="Must be one of: accept, auto_fix, flag, reject"
    )
    fixed_values: FixedFields = Field(
        default_factory=FixedFields,
        description="Corrected canonical field values (leave unchanged fields as null)"
    )
    reasoning: str = Field(
        description="Brief explanation of why this decision was chosen"
    )


class Tier2LLM:
    def __init__(
        self,
        api_token: Optional[str] = None,
        model_name: str = "openai/gpt-oss-120b",
        delay_seconds: float = 6.5,
    ):
        raw_key = api_token or os.getenv("GROQ_API_KEY")
        if not raw_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Run: $env:GROQ_API_KEY = 'gsk_your_key'"
            )
        self.api_key = raw_key.strip().strip("'").strip('"')
        primary = os.getenv("LOGBRIDGE_MODEL", model_name)
        self.models = [primary] + [
            m for m in ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
            if m != primary
        ]
        self.delay_seconds = delay_seconds
        self.client = Groq(api_key=self.api_key, max_retries=0)

    def _build_prompt(self, mapped_record: dict, tier1_reasons: list[str]) -> str:
        return (
            "You are a logistics data validation engine for LogBridge.\n"
            f"Allowed decisions (in increasing severity): {[d.value for d in Decision]}\n"
            f"Canonical schema fields: {list(SCHEMA.keys())}\n"
            f"Allowed canonical cities: {CITIES}\n"
            f"Known city aliases: {LOCATION_ALIASES}\n"
            f"Allowed cargo_type enum values: {SCHEMA['cargo_type'].allowed}\n"
            f"Numeric bounds: weight_kg in [0.1, 50000], volume_cbm in [0.01, 200], quantity in [1, 100000]\n"
            f"Tier 1 escalation reasons: {tier1_reasons}\n"
            f"Mapped record:\n{json.dumps(mapped_record, indent=2)}\n\n"
            "Validation & Resolution Rules:\n"
            "1. SEVERITY RULE: A record may have MULTIPLE errors. Always choose the MOST SEVERE decision:\n"
            "   accept (0) < auto_fix (1) < flag (2) < reject (3).\n"
            "2. 'accept': Record is completely valid and matches canonical types/formats.\n"
            "3. 'auto_fix': Safely normalize unambiguous/contextual errors and populate ONLY changed fields in `fixed_values`:\n"
            "   - city_variant: Fix typos or aliases (e.g. 'Dubia' -> 'Dubai', 'BOM'/'Bombay' -> 'Mumbai') to exact canonical city.\n"
            "   - invalid_enum: Fix typos/casing (e.g. 'Perishible' -> 'perishable') to allowed cargo_type.\n"
            "   - weight_as_text: Parse kg strings (e.g. '1,250 kg' -> float 1250.0).\n"
            "   - date_format / ambiguous_date: Convert slash dates to 'YYYY-MM-DD'. If a date like '05/03/2026' is ambiguous "
            "(5 Mar vs 3 May), compare both interpretations against the other date (pickup_date vs delivery_date) and pick the "
            "one where delivery_date >= pickup_date (within a normal transit window).\n"
            "4. 'flag': Escalate to human if:\n"
            "   - unit_mismatch: Non-kg units like 'lb' or 'lbs' (DO NOT auto-convert lb to kg).\n"
            "   - out_of_range: Numeric values outside schema bounds (e.g. weight_kg > 50000).\n"
            "   - date_order: delivery_date is before pickup_date under all valid interpretations.\n"
            "5. 'reject': Missing required field or completely unrecoverable data.\n"
            "Return ONLY valid JSON with exact keys: "
            '{"decision": "...", "fixed_values": {"field": value}, "reasoning": "..."}'
        )

    def resolve(self, mapped_record: dict, tier1_reasons: list[str]) -> dict:
        prompt = self._build_prompt(mapped_record, tier1_reasons)
        base_values = {
            k: v["value"] for k, v in mapped_record.get("fields", {}).items()
        }

        for attempt in range(4):
            active_model = self.models[attempt % len(self.models)]
            try:
                response = self.client.chat.completions.create(
                    model=active_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a strict JSON logistics validation engine. Output valid JSON only.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    response_format={"type": "json_object"},
                    reasoning_effort="low",
                    reasoning_format="hidden",
                    temperature=0.0,
                )
                time.sleep(self.delay_seconds)

                raw_content = response.choices[0].message.content or "{}"
                validated = ResolutionOutput.model_validate_json(raw_content)

                decision = validated.decision.lower().strip()
                if decision not in {d.value for d in Decision}:
                    decision = "flag"

                updates = validated.fixed_values.model_dump(exclude_none=True)
                resolved_values = dict(base_values)
                resolved_values.update(updates)

                return {
                    "decision": decision,
                    "fixed_values": resolved_values,
                    "reasoning": validated.reasoning or f"Resolved by {active_model}",
                }

            except Exception as e:
                err_str = str(e)
                if any(code in err_str for code in ("429", "rate_limit", "503", "overloaded")):
                    wait = 8.0 * (attempt + 1)
                    print(f"  [{active_model}] TPM limit hit. Waiting {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"  [{active_model} Error] {err_str}")
                    return {
                        "decision": "flag",
                        "fixed_values": base_values,
                        "reasoning": f"Groq API error fallback: {err_str}",
                    }

        return {
            "decision": "flag",
            "fixed_values": base_values,
            "reasoning": "All Groq fallback models busy or quota reached.",
        }