import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import time
import json
import re
from collections import Counter
import string
import pandas as pd
from utils.dataset_loader import load_and_cache_dataset
import config
from core.graph import create_supervisor_graph

def parse_args():
    parser = argparse.ArgumentParser(description="Run DROP QA Benchmark (LangGraph Edition)")
    parser.add_argument("--num_tasks", type=int, default=5, help="Number of tasks to evaluate")
    parser.add_argument("--supervised", action="store_true", help="Enable SupervisorAgent wrapper")
    return parser.parse_args()

def normalize_answer(s: str) -> str:
    """Lower case, remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    return white_space_fix(remove_articles(remove_punc(s.lower())))

def compute_f1(prediction: str, ground_truth: str) -> float:
    """
    Computes the token-level F1 score between prediction and ground truth.
    """
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def get_best_f1(prediction: str, ground_truth_item: dict) -> float:
    """
    Computes the maximum F1 score between prediction and all correct answers inside
    the DROP target structure (spans, number, dates).
    """
    candidates = []
    
    # 1. Spans
    spans = ground_truth_item.get("spans", [])
    if isinstance(spans, list) and len(spans) > 0:
        candidates.extend(spans)
        # Also try joining spans with a comma/space
        candidates.append(", ".join(spans))
        candidates.append(" ".join(spans))
        
    # 2. Number
    num = ground_truth_item.get("number", "")
    if num:
        candidates.append(str(num))
        
    # 3. Date
    date = ground_truth_item.get("date", {})
    if isinstance(date, dict):
        date_str = f"{date.get('day', '')} {date.get('month', '')} {date.get('year', '')}".strip()
        if date_str:
            candidates.append(date_str)
            
    if not candidates:
        return 0.0
        
    # Calculate max F1 across all possible formats
    return max(compute_f1(prediction, cand) for cand in candidates)

def main():
    args = parse_args()
    
    import datetime
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    outputs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
    os.makedirs(outputs_dir, exist_ok=True)
    trial = 1
    while True:
        output_path = os.path.join(outputs_dir, f"results_drop_{date_str}_{trial}.csv")
        if not os.path.exists(output_path):
            break
        trial += 1
        
    dataset = load_and_cache_dataset("ucinlp/drop", "validation")
    
    tasks = list(dataset)
    if args.num_tasks:
        tasks = tasks[:args.num_tasks]
        
    print(f"Starting LangGraph DROP evaluation on {len(tasks)} tasks (Supervised: {args.supervised})...")
    
    # Compile LangGraph graph
    app = create_supervisor_graph()
    
    results = []
    
    for idx, task in enumerate(tasks):
        section_id = task.get("section_id", f"drop_{idx}")
        passage = task.get("passage", "")
        question = task.get("question", "")
        answer_data = task.get("answers_spans", {}) or task.get("answer", {})
        
        # Format ground truth strings for display
        ground_truth_display = str(answer_data.get("spans", ""))
        
        print(f"\n[{idx+1}/{len(tasks)}] DROP Task ID: {section_id}")
        print(f"Passage (truncated): {passage[:150]}...")
        print(f"Question: {question}")
        
        prompt = f"Passage:\n{passage}\n\nQuestion:\n{question}\n\nPlease answer the question based on the passage above. Keep your answer brief and direct."
        
        # Initial state setup
        initial_state = {
            "global_task": prompt,
            "local_task": prompt,
            "agent_name": "DROPAgent",
            "supervised": args.supervised,
            "messages": [],
            "local_trace": [],
            "global_trace": [],
            "current_thought": "",
            "current_action": "",
            "current_observation": "",
            "error": None,
            "trigger_type": None,
            "decision": {},
            "guidance_count": 0,
            "stats": {
                "total_calls": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "latency_seconds": 0.0
            }
        }
        
        start_time = time.time()
        
        try:
            final_state = app.invoke(initial_state)
            
            # Extract final answer
            response = ""
            action = final_state.get("current_action", "")
            if action.startswith("final_answer:"):
                response = action.replace("final_answer:", "").strip()
            else:
                trace = final_state.get("local_trace", [])
                if trace:
                    last_step = trace[-1]
                    action_repr = last_step.get("action", "")
                    if "final_answer:" in action_repr:
                        response = action_repr.split("final_answer:")[-1].strip()
                if not response:
                    response = final_state.get("current_thought", "")
                    
            f1_score = get_best_f1(response, answer_data)
        except Exception as e:
            print(f"Execution Error: {e}")
            response = f"Error: {e}"
            f1_score = 0.0
            final_state = {}
            
        latency = time.time() - start_time
        
        # Extract supervisor stats
        stats = final_state.get("stats", {}) if final_state else {}
        sup_calls = stats.get("total_calls", 0)
        sup_in_tokens = stats.get("total_input_tokens", 0)
        sup_out_tokens = stats.get("total_output_tokens", 0)
        sup_latency = stats.get("latency_seconds", 0.0)
            
        print(f"Prediction: {response} | Ground Truth: {ground_truth_display}")
        print(f"F1 Score: {f1_score:.2f} | Latency: {latency:.2f}s")
        
        results.append({
            "section_id": section_id,
            "question": question,
            "predicted_answer": response,
            "ground_truth": ground_truth_display,
            "f1_score": f1_score,
            "latency": latency,
            "supervisor_calls": sup_calls,
            "supervisor_input_tokens": sup_in_tokens,
            "supervisor_output_tokens": sup_out_tokens,
            "supervisor_latency": sup_latency
        })
        
    df = pd.DataFrame(results)
    # Ensure the output directory exists
    output_dir_path = os.path.dirname(os.path.abspath(output_path))
    if output_dir_path:
        os.makedirs(output_dir_path, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nDROP evaluation completed. Saved to {output_path}")
    print(f"Mean F1 Score: {df['f1_score'].mean() * 100:.2f}%")
    print(f"Mean Latency: {df['latency'].mean():.2f}s")

if __name__ == "__main__":
    main()
