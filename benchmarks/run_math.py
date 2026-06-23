import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import time
import json
import re
import pandas as pd
from utils.dataset_loader import load_and_cache_dataset
import config
from core.graph import create_supervisor_graph

def parse_args():
    parser = argparse.ArgumentParser(description="Run Math Reasoning Benchmarks (LangGraph Edition)")
    parser.add_argument("--dataset", type=str, choices=["gsm-hard", "aime-2024"], default="gsm-hard", help="Which math dataset to run")
    parser.add_argument("--num_tasks", type=int, default=5, help="Number of tasks to evaluate")
    parser.add_argument("--supervised", action="store_true", help="Enable SupervisorAgent wrapper")
    return parser.parse_args()

def extract_numerical_answer(text: str) -> str:
    """
    Extracts the final numerical answer from LLM output.
    Looks for LaTeX boxes, markdown bold, or last numbers.
    """
    if not text:
        return ""
    text_str = str(text).strip()
    
    # Try finding box like \boxed{123}
    boxed_match = re.search(r"\\boxed\{([+-]?\d+(?:\.\d+)?)\}", text_str)
    if boxed_match:
        return boxed_match.group(1)
        
    # Try finding bold number at the end: **123**
    bold_match = re.search(r"\*\*([+-]?\d+(?:\.\d+)?)\*\*", text_str)
    if bold_match:
        return bold_match.group(1)
        
    # Look for last sequence of numbers
    numbers = re.findall(r"[+-]?\d+(?:\.\d+)?", text_str)
    if numbers:
        return numbers[-1]
        
    return text_str

def main():
    args = parse_args()
    
    dataset_name = "reasoning-machines/gsm-hard" if args.dataset == "gsm-hard" else "HuggingFaceH4/aime_2024"
    import datetime
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    outputs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
    os.makedirs(outputs_dir, exist_ok=True)
    trial = 1
    while True:
        output_path = os.path.join(outputs_dir, f"results_{args.dataset}_{date_str}_{trial}.csv")
        if not os.path.exists(output_path):
            break
        trial += 1
    
    data = load_and_cache_dataset(dataset_name, "train")
    
    # Detect schema columns
    question_col = "problem" if "problem" in data.column_names else ("input" if "input" in data.column_names else "question")
    target_col = "answer" if "answer" in data.column_names else ("target" if "target" in data.column_names else "output")
    
    tasks = list(data)
    if args.num_tasks:
        tasks = tasks[:args.num_tasks]
        
    print(f"Starting LangGraph math evaluation on {len(tasks)} tasks (Supervised: {args.supervised})...")
    
    # Compile graph
    app = create_supervisor_graph()
    
    results = []
    
    for idx, task in enumerate(tasks):
        question = task.get(question_col, "")
        ground_truth = str(task.get(target_col, "")).strip()
        
        print(f"\n[{idx+1}/{len(tasks)}] Math Task")
        print(f"Question: {question[:150]}...")
        
        prompt = f"{question}\n\nPlease output your final answer as a number inside a box like: \\boxed{{your_answer}}."
        
        # Initial state setup
        initial_state = {
            "global_task": prompt,
            "local_task": prompt,
            "agent_name": "MathAgent",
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
            
            # Extract answer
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
            
            pred_num = extract_numerical_answer(response)
            success = (pred_num == ground_truth or pred_num.replace(",", "") == ground_truth.replace(",", ""))
        except Exception as e:
            print(f"Execution Error: {e}")
            response = f"Error: {e}"
            pred_num = ""
            success = False
            final_state = {}
            
        latency = time.time() - start_time
        
        # Fetch supervisor metrics
        stats = final_state.get("stats", {}) if final_state else {}
        sup_calls = stats.get("total_calls", 0)
        sup_in_tokens = stats.get("total_input_tokens", 0)
        sup_out_tokens = stats.get("total_output_tokens", 0)
        sup_latency = stats.get("latency_seconds", 0.0)
            
        print(f"Prediction Value: {pred_num} | Expected: {ground_truth}")
        print(f"Result: {'SUCCESS' if success else 'FAILURE'} | Latency: {latency:.2f}s")
        
        results.append({
            "index": idx,
            "question": question,
            "predicted_text": response,
            "predicted_value": pred_num,
            "ground_truth": ground_truth,
            "success": int(success),
            "latency": latency,
            "supervisor_calls": sup_calls,
            "supervisor_input_tokens": sup_in_tokens,
            "supervisor_output_tokens": sup_out_tokens,
            "supervisor_latency": sup_latency
        })
        
    df = pd.DataFrame(results)
    # Ensure the output directory exists
    output_dir = os.path.dirname(os.path.abspath(output_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nMath evaluation completed. Saved to {output_path}")
    print(f"Accuracy: {df['success'].mean() * 100:.2f}%")
    print(f"Mean Latency: {df['latency'].mean():.2f}s")

if __name__ == "__main__":
    main()
