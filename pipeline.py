from parsers import load_dataset
from mapper import map_record
from tier1 import Tier1Checker
from tier2_llm import Tier2LLM


def run_pipeline(tag: str, api_token: str = None) -> list[dict]:
    tier1 = Tier1Checker()
    tier2 = Tier2LLM(api_token=api_token)
    results = []

    for rec in load_dataset(tag):
        mapped = map_record(rec)
        t1_res = tier1.check(mapped)

        if t1_res.status == "decided":
            results.append({
                "record_id": rec["record_id"],
                "tier": "tier1",
                "decision": t1_res.decision.value,
                "values": t1_res.values,
                "reasons": t1_res.reasons,
            })
        else:
            t2_res = tier2.resolve(mapped, t1_res.reasons)
            results.append({
                "record_id": rec["record_id"],
                "tier": "tier2_llm",
                "decision": t2_res["decision"],
                "values": t2_res["fixed_values"],
                "reasons": [t2_res["reasoning"]],
            })

    return results


if __name__ == "__main__":
    output = run_pipeline("noise30")
    print(f"Processed {len(output)} records.")