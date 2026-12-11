"""
Block 7: Publication Ablation & Safety Benchmark Runner for LogBridge.
"""
import hashlib
import json
import time
from pathlib import Path
from parsers import load_dataset, load_labels
from mapper import map_record, values
from tier1 import Tier1Checker, rules_only_decision
from tier2_llm import Tier2LLM

RESULTS_DIR = Path(__file__).parent / "results"
CACHE_PATH = RESULTS_DIR / "llm_cache.json"


def _load_cache() -> dict:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text())
    return {}


def _save_cache(cache: dict):
    CACHE_PATH.write_text(json.dumps(cache, indent=2))


def _cached_resolve(tier2: Tier2LLM, mapped: dict, reasons: list[str], cache: dict) -> dict:
    key = hashlib.sha256(
        json.dumps({"m": tier2.models[0], "r": mapped, "why": reasons}, sort_keys=True).encode()
    ).hexdigest()[:24]
    if key in cache:
        return cache[key]
    out = tier2.resolve(mapped, reasons)
    cache[key] = out
    _save_cache(cache)
    return out


def _evaluate_predictions(records, labels, preds) -> dict:
    total = len(records)
    correct = needless_flags = unsafe_accepts = wrong_autofixes = 0
    for rec in records:
        rid = rec["record_id"]
        exp_dec = labels[rid]["expected_decision"]
        clean_vals = labels[rid].get("clean_values", {})
        pred_dec, pred_vals = preds[rid]

        if pred_dec == exp_dec:
            correct += 1
        if exp_dec in ("accept", "auto_fix") and pred_dec in ("flag", "reject"):
            needless_flags += 1
        if exp_dec in ("flag", "reject") and pred_dec in ("accept", "auto_fix"):
            unsafe_accepts += 1
        if exp_dec in ("accept", "auto_fix") and pred_dec in ("accept", "auto_fix") and clean_vals:
            for k, expected_v in clean_vals.items():
                if expected_v is not None and pred_vals.get(k) != expected_v:
                    wrong_autofixes += 1
                    break

    return {
        "accuracy_pct": round(100.0 * correct / total, 2),
        "needless_flags": needless_flags,
        "unsafe_accepts": unsafe_accepts,
        "wrong_autofixes": wrong_autofixes,
    }


def run_ablation(tag: str, tier2: Tier2LLM, cache: dict, run_llm_only: bool = False) -> dict:
    labels = load_labels(tag)
    records = load_dataset(tag)
    total = len(records)

    t1_rules, t1_hybrid = Tier1Checker(), Tier1Checker()
    rules_preds, hybrid_preds = {}, {}
    hybrid_calls = 0

    t0_h = time.perf_counter()
    for i, rec in enumerate(records, 1):
        rid = rec["record_id"]
        mapped = map_record(rec)

        r_res = t1_rules.check(mapped)
        rules_preds[rid] = (rules_only_decision(r_res).value, r_res.values)

        h_res = t1_hybrid.check(mapped)
        if h_res.status == "decided":
            hybrid_preds[rid] = (h_res.decision.value, h_res.values)
        else:
            hybrid_calls += 1
            t2_out = _cached_resolve(tier2, mapped, h_res.reasons, cache)
            hybrid_preds[rid] = (t2_out["decision"], t2_out["fixed_values"])
            print(f"  [{tag} Hybrid] Escalated #{hybrid_calls} (rec {i}/{total}) -> {t2_out['decision']}")
    hybrid_ms = round(((time.perf_counter() - t0_h) * 1000.0) / total, 2)

    summary = {
        "dataset": tag,
        "total": total,
        "rules_only": {**_evaluate_predictions(records, labels, rules_preds), "llm_calls": 0},
        "hybrid": {
            **_evaluate_predictions(records, labels, hybrid_preds),
            "llm_calls": hybrid_calls,
            "escalation_pct": round(100.0 * hybrid_calls / total, 1),
            "avg_latency_ms": hybrid_ms,
        },
    }

    if run_llm_only:
        llm_preds = {}
        seen_sids = set()
        llm_calls = 0
        t0_l = time.perf_counter()
        for i, rec in enumerate(records, 1):
            rid = rec["record_id"]
            mapped = map_record(rec)
            vals = values(mapped)
            sid = vals.get("shipment_id")
            if sid and sid in seen_sids:
                llm_preds[rid] = ("reject", vals)
            else:
                if sid:
                    seen_sids.add(sid)
                llm_calls += 1
                t2_out = _cached_resolve(tier2, mapped, ["Direct LLM Benchmark"], cache)
                llm_preds[rid] = (t2_out["decision"], t2_out["fixed_values"])
            if i % 10 == 0:
                print(f"  [{tag} LLM-Only] Progress: {i}/{total} records...")
        llm_ms = round(((time.perf_counter() - t0_l) * 1000.0) / total, 2)
        summary["llm_only"] = {
            **_evaluate_predictions(records, labels, llm_preds),
            "llm_calls": llm_calls,
            "avg_latency_ms": llm_ms,
        }

    print(f"\n==================== {tag.upper()} (N={total}) ====================")
    r = summary["rules_only"]
    h = summary["hybrid"]
    print(f"Rules-Only | Acc: {r['accuracy_pct']:6.2f}% | Calls:   0 | NeedlessFlag: {r['needless_flags']} | UnsafeAcc: {r['unsafe_accepts']} | WrongFix: {r['wrong_autofixes']}")
    if "llm_only" in summary:
        l = summary["llm_only"]
        print(f"LLM-Only   | Acc: {l['accuracy_pct']:6.2f}% | Calls: {l['llm_calls']:3d} | NeedlessFlag: {l['needless_flags']} | UnsafeAcc: {l['unsafe_accepts']} | WrongFix: {l['wrong_autofixes']} | Latency: {l['avg_latency_ms']:.2f} ms/rec")
    print(f"Hybrid     | Acc: {h['accuracy_pct']:6.2f}% | Calls: {h['llm_calls']:3d} ({h['escalation_pct']}%) | NeedlessFlag: {h['needless_flags']} | UnsafeAcc: {h['unsafe_accepts']} | WrongFix: {h['wrong_autofixes']} | Latency: {h['avg_latency_ms']:.2f} ms/rec")
    return summary


if __name__ == "__main__":
    RESULTS_DIR.mkdir(exist_ok=True)
    cache = _load_cache()
    tier2 = Tier2LLM()
    all_results = {}
    for tag in ("noise10", "noise30", "noise50"):
        all_results[tag] = run_ablation(tag, tier2, cache, run_llm_only=(tag == "noise30"))

    out_path = RESULTS_DIR / "ablation_summary.json"
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved full metrics to {out_path}")