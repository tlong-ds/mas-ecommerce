import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import time
import json
import pandas as pd
from utils.dataset_loader import load_and_cache_dataset
import config
from core.graph import create_supervisor_graph

def parse_args():
    parser = argparse.ArgumentParser(description="Run GAIA Benchmark (LangGraph Edition)")
    parser.add_argument("--num_tasks", type=int, default=5, help="Number of tasks to evaluate")
    parser.add_argument("--level", type=int, choices=[1, 2, 3], default=None, help="Filter by GAIA task level")
    parser.add_argument("--supervised", action="store_true", help="Enable SupervisorAgent wrapper")
    return parser.parse_args()

def evaluate_answer(pred: str, target: str) -> bool:
    """
    Standard GAIA answer matching (case-insensitive, strip whitespace, basic checks).
    """
    if not pred or not target:
        return False
    pred_str = str(pred).strip().lower()
    target_str = str(target).strip().lower()
    return target_str in pred_str or pred_str in target_str

def main():
    args = parse_args()
    
    import datetime
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    outputs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
    os.makedirs(outputs_dir, exist_ok=True)
    trial = 1
    while True:
        output_path = os.path.join(outputs_dir, f"results_gaia_{date_str}_{trial}.csv")
        if not os.path.exists(output_path):
            break
        trial += 1
        
    dataset = load_and_cache_dataset("gaia-benchmark/GAIA", "validation", "2023_all")
    
    tasks = []
    for item in dataset:
        if args.level and item.get("level") != args.level:
            continue
        tasks.append(item)
        
    if args.num_tasks:
        tasks = tasks[:args.num_tasks]
        
    print(f"Starting LangGraph GAIA evaluation on {len(tasks)} tasks (Supervised: {args.supervised})...")
    
    # Initialize the compiled LangGraph workflow
    app = create_supervisor_graph()
    
    results = []
    
    for idx, task in enumerate(tasks):
        task_id = task.get("task_id", f"task_{idx}")
        question = task.get("question", "")
        level = task.get("level", 1)
        ground_truth = task.get("Answer", "")
        file_name = task.get("file_name", "")
        
        print(f"\n[{idx+1}/{len(tasks)}] Level {level} Task ID: {task_id}")
        print(f"Question: {question[:150]}...")
        
        prompt = question
        if file_name:
            prompt = f"Using file: '{file_name}' if available locally.\n{question}"
            
        # Initial workflow state setup
        initial_state = {
            "global_task": prompt,
            "local_task": prompt,
            "agent_name": "GAIAAgent",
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
        
        # Execute workflow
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
                    
            success = evaluate_answer(response, ground_truth)
        except Exception as e:
            print(f"Agent execution encountered error: {e}")
            response = f"Execution Error: {e}"
            success = False
            final_state = {}
            
        latency = time.time() - start_time
        
        # Extract supervisor performance counters
        stats = final_state.get("stats", {}) if final_state else {}
        sup_calls = stats.get("total_calls", 0)
        sup_in_tokens = stats.get("total_input_tokens", 0)
        sup_out_tokens = stats.get("total_output_tokens", 0)
        sup_latency = stats.get("latency_seconds", 0.0)
            
        print(f"Result: {'SUCCESS' if success else 'FAILURE'}")
        print(f"Prediction: {response}")
        print(f"Ground Truth: {ground_truth}")
        print(f"Latency: {latency:.2f}s | Supervisor Latency: {sup_latency:.2f}s")
        
        results.append({
            "task_id": task_id,
            "level": level,
            "success": int(success),
            "prediction": response,
            "ground_truth": ground_truth,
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
    print(f"\nGAIA evaluation completed. Results saved to {output_path}")
    print(f"Accuracy: {df['success'].mean() * 100:.2f}%")
    print(f"Mean Latency: {df['latency'].mean():.2f}s")

if __name__ == "__main__":
    main()
