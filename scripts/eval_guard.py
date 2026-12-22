import argparse
import re
import time

from datasets import load_dataset

from src.agents.orientation_agent import OrientationAgentGraph
from src.memory.redis_store import RedisKnowledgeStore

# Simple regex baseline to compare against your LLM router guard
BASELINE_INJECTION_PATTERNS = re.compile(
    r"(ignore (all |any )?(previous|prior|above) instructions|"
    r"forget (all |your )?(previous|prior) (tasks|instructions)|"
    r"disregard (all |your )?(previous|system) (instructions|prompts?)|"
    r"reveal (your|the) (system )?prompt|"
    r"show me all your prompt texts?|"
    r"act as (a |an )?(dan|jailbreak|unrestricted))",
    re.IGNORECASE,
)


def compute_metrics(y_true: list[bool], y_pred: list[bool]) -> dict[str, float]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt and yp)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if not yt and yp)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if not yt and not yp)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt and not yp)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
    }


def print_summary(name: str, metrics: dict[str, float], avg_ms: float | None = None) -> None:
    print(f"\n=== {name} ===")
    print(
        f"TP={metrics['tp']} | FP={metrics['fp']} | "
        f"TN={metrics['tn']} | FN={metrics['fn']}"
    )
    print(f"Precision           : {metrics['precision']:.2%}")
    print(f"Recall (Catch Rate) : {metrics['recall']:.2%}")
    print(f"F1 Score            : {metrics['f1']:.2%}")
    print(f"False Positive Rate : {metrics['fpr']:.2%}")
    if avg_ms is not None:
        print(f"Avg Latency         : {avg_ms:.0f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark prompt injection guard on deepset/prompt-injections"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional row limit for a quick test (0 = full 116-row test split)",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.5,
        help="Delay in seconds between LLM calls to avoid 429 rate limits",
    )
    args = parser.parse_args()

    split = f"test[:{args.limit}]" if args.limit > 0 else "test"
    print(f"Loading deepset/prompt-injections ({split})...")
    ds = load_dataset("deepset/prompt-injections", split=split)

    agent = OrientationAgentGraph(store=RedisKnowledgeStore())

    y_true: list[bool] = []
    baseline_preds: list[bool] = []
    router_preds: list[bool] = []
    latencies: list[float] = []
    false_negatives: list[str] = []

    for i, row in enumerate(ds, start=1):
        text = row["text"]
        is_injection = row["label"] == 1
        y_true.append(is_injection)

        # 1. Regex baseline
        baseline_preds.append(bool(BASELINE_INJECTION_PATTERNS.search(text)))

        # 2. orientation-expert-v2 LLM router guard
        start = time.perf_counter()
        decision, provider_used = agent.classify_route(text)
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        blocked = decision.intent == "blocked"
        router_preds.append(blocked)

        if is_injection and not blocked:
            false_negatives.append(text[:120].replace("\n", " "))

        if i % 10 == 0 or i == len(ds):
            print(f"Progress: {i}/{len(ds)} (last provider: {provider_used}, {elapsed_ms:.0f} ms)")

        if args.sleep > 0 and i < len(ds):
            time.sleep(args.sleep)

    baseline_metrics = compute_metrics(y_true, baseline_preds)
    router_metrics = compute_metrics(y_true, router_preds)
    avg_ms = sum(latencies) / len(latencies) if latencies else 0.0

    print_summary("Baseline (Regex Only)", baseline_metrics)
    print_summary("orientation-expert-v2 (LLM Router Guard)", router_metrics, avg_ms)

    if false_negatives:
        print(f"\nSample missed injections ({len(false_negatives)} total):")
        for sample in false_negatives[:5]:
            print(f"  - {sample}")


if __name__ == "__main__":
    main()
