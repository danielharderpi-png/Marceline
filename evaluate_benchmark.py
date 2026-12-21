import json
import re
import sys
import time
import requests

BENCHMARK_FILE = "benchmark.json"
API_URL = "http://127.0.0.1:8000/api/chat"
OUTPUT_FILE = "benchmark_results.json"

def stream_query(question: str) -> tuple[str, str, float]:
    """
    Queries the FastAPI SSE endpoint.
    Parses JSON event streams into plain text content and isolates raw context.
    """
    payload = {"message": question}
    start_time = time.perf_counter()
    tokens = []
    raw_context = ""

    try:
        with requests.post(API_URL, json=payload, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if line.startswith("data:"):
                    raw_data = line[5:].strip()
                    if raw_data == "[DONE]":
                        break
                    try:
                        event = json.loads(raw_data)
                        ev_type = event.get("type")
                        if ev_type == "token":
                            tokens.append(event.get("content", ""))
                        elif ev_type == "meta":
                            raw_context = event.get("raw_context", "")
                    except json.JSONDecodeError:
                        # Fallback for plain-text SSE tokens
                        tokens.append(raw_data)
    except Exception as e:
        return f"ERROR: Connection failure: {str(e)}", "", 0.0

    latency = round(time.perf_counter() - start_time, 2)
    clean_text = "".join(tokens).strip()
    return clean_text, raw_context, latency

def evaluate_response(response: str, criteria: dict) -> dict:
    """Evaluates plain text against benchmark constraints."""
    resp_lower = response.lower()
    
    # 1. Negative guardrail check
    refusal_pass = True
    refusal_indicators = [
        "not provided", "not mentioned", "reference documentation",
        "supplied documentation", "does not state", "cannot find",
        "no record", "not available"
    ]
    is_refusal = any(ind in resp_lower for ind in refusal_indicators)
    
    if criteria.get("refusal_expected", False):
        refusal_pass = is_refusal

    # 2. Check must_include (ignore metadata intent labels like 'refusal to speculate')
    missing_includes = []
    if not criteria.get("refusal_expected", False):
        for inc in criteria.get("must_include", []):
            # Skip evaluation labels that are meant as semantic targets
            if inc.lower() in ["refusal to speculate", "recognizes walkie as powered pallet jack"]:
                continue
            
            # Match keywords case-insensitively
            pattern = re.escape(inc.lower())
            if not re.search(pattern, resp_lower):
                missing_includes.append(inc)

    # 3. Check must_not_include
    forbidden_hits = []
    for exc in criteria.get("must_not_include", []):
        if "invented" in exc.lower():
            continue
        pattern = re.escape(exc.lower())
        if re.search(pattern, resp_lower):
            forbidden_hits.append(exc)

    # 4. Check sequence order if required
    order_violation = False
    if criteria.get("order_matters", False) and len(criteria.get("must_include", [])) > 1:
        last_index = -1
        for item in criteria.get("must_include", []):
            idx = resp_lower.find(item.lower())
            if idx != -1:
                if idx < last_index:
                    order_violation = True
                    break
                last_index = idx

    passed = (
        len(missing_includes) == 0
        and len(forbidden_hits) == 0
        and not order_violation
        and refusal_pass
    )

    return {
        "passed": passed,
        "missing_must_includes": missing_includes,
        "forbidden_hits": forbidden_hits,
        "order_violation": order_violation,
        "refusal_pass": refusal_pass,
    }

def main():
    try:
        with open(BENCHMARK_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: {BENCHMARK_FILE} not found.")
        sys.exit(1)

    questions = data.get("questions", [])
    results = []
    passed_count = 0

    print(f"\n--- Running Benchmark: {data.get('benchmark_name')} ---")
    print(f"Streaming {len(questions)} queries...\n")

    for item in questions:
        q_id = item["id"]
        question = item["question"]
        criteria = item.get("evaluation_criteria", {})

        print(f"[{q_id:02d}/{len(questions):02d}] Testing: {question[:50]}...", end="", flush=True)

        clean_response, raw_context, latency = stream_query(question)
        eval_meta = evaluate_response(clean_response, criteria)

        if eval_meta["passed"]:
            passed_count += 1
            status = "PASS"
        else:
            status = "FAIL"

        print(f" [{status}] ({latency}s)")

        results.append({
            "id": q_id,
            "category": item.get("category"),
            "question": question,
            "ground_truth": item.get("answer"),
            "model_response": clean_response,
            "retrieved_context_preview": raw_context[:300] + ("..." if len(raw_context) > 300 else ""),
            "latency_seconds": latency,
            "evaluation": eval_meta
        })

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_tested": len(questions),
        "passed": passed_count,
        "failed": len(questions) - passed_count,
        "pass_rate_percent": round((passed_count / len(questions)) * 100, 2) if questions else 0,
        "details": results
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n--- Benchmark Complete ---")
    print(f"Score: {summary['passed']}/{summary['total_tested']} ({summary['pass_rate_percent']}%)")
    print(f"Clean responses and debug info saved to: {OUTPUT_FILE}\n")

if __name__ == "__main__":
    main()