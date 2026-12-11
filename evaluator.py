import json
import time
from pathlib import Path
from collections import defaultdict
from parsers import load_labels
from pipeline import run_pipeline

RESULTS_DIR = Path(__file__).parent / "results"

def evaluate_pipeline(tag: str, api_token: str = None) -> dict:
    RESULTS_DIR.mkdir(exist_ok=True)
    labels = load_labels(tag)
    
    start_time = time.perf_counter()
    pipeline_results = run_pipeline(tag, api_token)
    elapsed_ms = (time.perf_counter() - start_time) * 1000

    total = len(pipeline_results)
    correct_decisions = 0
    t1_count, t2_count = 0, 0
    errors_log = []

    for res in pipeline_results:
        rid = res["record_id"]
        exp = labels[rid]["expected_decision"]

        if res["tier"] == "tier1":
            t1_count += 1
        else:
            t2_count += 1

        if res["decision"] == exp:
            correct_decisions += 1
        else:
            errors_log.append({
                "record_id": rid,
                "error_type": labels[rid]["error_type"],
                "expected": exp,
                "predicted": res["decision"],
                "tier": res["tier"],
                "reasons": res["reasons"]
            })

    accuracy = correct_decisions / total if total > 0 else 0.0
    avg_latency = elapsed_ms / total if total > 0 else 0.0

    # Save detailed error logs for Qualitative Analysis in the paper
    with open(RESULTS_DIR / f"{tag}_error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(errors_log, f, indent=2)

    print(
        f"Dataset: {tag:8s} | Total: {total:3d} | "
        f"Tier 1: {t1_count:2d} ({t1_count/total:5.1%}) | "
        f"Tier 2: {t2_count:2d} ({t2_count/total:5.1%}) | "
        f"Accuracy: {accuracy:5.1%} | "
        f"Avg Latency: {avg_latency:6.2f} ms/rec"
    )

    return {
        "tag": tag,
        "total": total,
        "tier1_handled": t1_count,
        "tier2_handled": t2_count,
        "accuracy": accuracy,
        "avg_latency_ms": avg_latency,
        "misclassifications": len(errors_log)
    }

if __name__ == "__main__":
    print("=" * 85)
    print("LOGBRIDGE PIPELINE EVALUATION BENCHMARK (RESEARCH METRICS ENABLED)")
    print("=" * 85)
    
    summary = []
    for tag in ("noise10", "noise30", "noise50"):
        summary.append(evaluate_pipeline(tag))
        
    print("=" * 85)
    
    # Save benchmark table output
    with open(RESULTS_DIR / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)