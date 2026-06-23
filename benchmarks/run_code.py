import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import time
import json
import re
import multiprocessing
import pandas as pd
from utils.dataset_loader import load_and_cache_dataset
import config
from core.graph import create_supervisor_graph

def parse_args():
    parser = argparse.ArgumentParser(description="Run Code Generation Benchmarks (LangGraph Edition)")
    parser.add_argument("--dataset", type=str, choices=["humaneval", "mbpp"], default="humaneval", help="Which coding dataset to run")
    parser.add_argument("--num_tasks", type=int, default=5, help="Number of tasks to evaluate")
    parser.add_argument("--supervised", action="store_true", help="Enable SupervisorAgent wrapper")
    return parser.parse_args()

def extract_code_block(text: str) -> str:
    """
    Extracts the python code block from markdown formatting.
    """
    if not text:
        return ""
    text_str = str(text)
    
    # Try markdown python block first
    code_match = re.search(r"```python\s*(.*?)\s*```", text_str, re.DOTALL | re.IGNORECASE)
    if code_match:
        return code_match.group(1)
        
    # Try generic markdown block
    code_match = re.search(r"```\s*(.*?)\s*```", text_str, re.DOTALL)
    if code_match:
        return code_match.group(1)
        
    return text_str

def execute_eval_code(code_to_run: str, result_queue: multiprocessing.Queue):
    """
    Target function to run inside a separate process for sandbox isolation and timeouts.
    """
    try:
        # Standard execution dict
        exec_globals = {}
        exec(code_to_run, exec_globals)
        result_queue.put((True, "Success"))
    except Exception as e:
        result_queue.put((False, str(e)))

def test_code_correctness(code_str: str, test_suite: str, timeout: float = 3.0) -> bool:
    """
    Compiles and executes the generated code with tests inside a timeout block.
    """
    full_code = f"{code_str}\n\n{test_suite}"
    
    result_queue = multiprocessing.Queue()
    process = multiprocessing.Process(target=execute_eval_code, args=(full_code, result_queue))
    process.start()
    process.join(timeout)
    
    if process.is_alive():
        # Process timed out
        process.terminate()
        process.join()
        return False
        
    if not result_queue.empty():
        success, msg = result_queue.get()
        return success
        
    return False

def main():
    args = parse_args()
    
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
    
    dataset_name = "openai/openai_humaneval" if args.dataset == "humaneval" else "google-research-datasets/mbpp"
    
    data = load_and_cache_dataset(dataset_name, "test")
    
    tasks = list(data)
    if args.num_tasks:
        tasks = tasks[:args.num_tasks]
        
    print(f"Starting LangGraph coding evaluation on {len(tasks)} tasks (Supervised: {args.supervised})...")
    
    # Initialize LangGraph graph
    app = create_supervisor_graph()
    
    results = []
    
    for idx, task in enumerate(tasks):
        task_id = task.get("task_id", f"code_{idx}")
        
        # Format task details based on dataset type
        if args.dataset == "humaneval":
            prompt_instruction = task.get("prompt", "")
            test_suite = task.get("test", "")
            expected_entry = task.get("entry_point", "")
            # Direct prompt completion instruction
            prompt = f"Complete the following Python function. Make sure to return only the complete function implementation including the header:\n{prompt_instruction}"
        else:
            # MBPP format
            prompt_instruction = task.get("text", "")
            test_list = task.get("test_list", [])
            setup_code = task.get("test_setup_code", "")
            test_suite = (setup_code + "\n" + "\n".join(test_list)) if setup_code else "\n".join(test_list)
            prompt = f"Write a Python function to solve the following problem:\n{prompt_instruction}\n\nMake sure the function code runs successfully."
            
        print(f"\n[{idx+1}/{len(tasks)}] Coding Task ID: {task_id}")
        print(f"Instruction: {prompt_instruction[:150]}...")
        
        # Initial state setup
        initial_state = {
            "global_task": prompt,
            "local_task": prompt,
            "agent_name": "CodeAgent",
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
            
            # Extract final answer code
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
            
            extracted_code = extract_code_block(response)
            success = test_code_correctness(extracted_code, test_suite)
        except Exception as e:
            print(f"Execution Error: {e}")
            response = f"Error: {e}"
            extracted_code = ""
            success = False
            final_state = {}
            
        latency = time.time() - start_time
        
        # Extract supervisor stats
        stats = final_state.get("stats", {}) if final_state else {}
        sup_calls = stats.get("total_calls", 0)
        sup_in_tokens = stats.get("total_input_tokens", 0)
        sup_out_tokens = stats.get("total_output_tokens", 0)
        sup_latency = stats.get("latency_seconds", 0.0)
            
        print(f"Result: {'SUCCESS' if success else 'FAILURE'} | Latency: {latency:.2f}s")
        
        results.append({
            "task_id": task_id,
            "prompt_instruction": prompt_instruction,
            "generated_code": extracted_code,
            "test_suite": test_suite,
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
    print(f"\nCode evaluation completed. Saved to {output_path}")
    print(f"Accuracy: {df['success'].mean() * 100:.2f}%")
    print(f"Mean Latency: {df['latency'].mean():.2f}s")

if __name__ == "__main__":
    main()
