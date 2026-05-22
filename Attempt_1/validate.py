import json
import os
import sys

# Required files
REQUIRED_FILES = [
    "kb",
    "queries.json",
    "artifacts/chunks.json",
    "artifacts/retrieval.json",
    "artifacts/answers.json",
    "artifacts/eval.json"
]

def validate():
    success = True
    
    print("--- Starting Validation ---")
    # 1. Existence check
    for path in REQUIRED_FILES:
        if not os.path.exists(path):
            print(f"[FAIL] Missing required path: {path}")
            success = False
            
    if not success:
        sys.exit(1)
        
    # 2. Validity of JSON
    try:
        with open("queries.json", "r", encoding="utf-8") as f: queries = json.load(f)
        with open("artifacts/chunks.json", "r", encoding="utf-8") as f: chunks = json.load(f)
        with open("artifacts/retrieval.json", "r", encoding="utf-8") as f: retrieval = json.load(f)
        with open("artifacts/answers.json", "r", encoding="utf-8") as f: answers = json.load(f)
        with open("artifacts/eval.json", "r", encoding="utf-8") as f: eval_data = json.load(f)
        
        # also verify llm_calls.jsonl if present
        if os.path.exists("llm_calls.jsonl"):
            with open("llm_calls.jsonl", "r", encoding="utf-8") as f:
                for line in f:
                    json.loads(line)
    except Exception as e:
        print(f"[FAIL] JSON parsing error: {e}")
        sys.exit(1)
        
    # 3. Processed count
    q_ids_eval = [q["query_id"] for q in eval_data.get("evaluations", [])]
    if len(queries) != len(q_ids_eval):
        print(f"[FAIL] Not all queries processed. Expected {len(queries)}, got {len(q_ids_eval)}")
        success = False
        
    # 4 & 5. Retrieval checks
    retrieval_map = {}
    for r in retrieval:
        retrieval_map[r["query_id"]] = [c["chunk_id"] for c in r["top_k"]]
        if len(r["top_k"]) < 3:
            print(f"[FAIL] Query {r['query_id']} has less than 3 retrieved chunks.")
            success = False
        for chk in r["top_k"]:
            if not isinstance(chk["score"], (int, float)):
                print(f"[FAIL] Query {r['query_id']} has non-numeric score: {chk['score']}")
                success = False
                
    # 6, 7 & 8. Answers check
    allowed_answer_labels = ["grounded_answer", "insufficient_context"]
    for ans in answers:
        if ans["answer_label"] not in allowed_answer_labels:
            print(f"[FAIL] Invalid answer label: {ans['answer_label']} for {ans['query_id']}")
            success = False
            
        if ans["answer_label"] == "grounded_answer" and len(ans["citations"]) == 0:
            print(f"[FAIL] Grounded answer missing citations: {ans['query_id']}")
            success = False
            
        retrieved_chunks = retrieval_map.get(ans["query_id"], [])
        for used_id in ans.get("used_chunk_ids", []):
            if used_id not in retrieved_chunks:
                print(f"[FAIL] Citation chunk '{used_id}' not in retrieved chunks for {ans['query_id']}")
                success = False

    # 9 & 10. Evaluation checks
    allowed_eval_status = ["hit", "partial_hit", "miss"]
    for ev in eval_data.get("evaluations", []):
        if ev["retrieval_status"] not in allowed_eval_status:
            print(f"[FAIL] Invalid evaluation status: {ev['retrieval_status']}")
            success = False
            
    if "top3_hit_rate" not in eval_data or "hits" not in eval_data:
        print("[FAIL] Aggregate evaluation summary missing keys.")
        success = False
        
    if success:
        print("[PASS] All validations passed successfully!")
        sys.exit(0)
    else:
        print("[FAIL] Validation failed.")
        sys.exit(1)

if __name__ == "__main__":
    validate()
