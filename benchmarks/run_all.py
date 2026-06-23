import os
import sys
import argparse
import subprocess
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="Master Benchmarking Runner for SupervisorAgent Reproduction")
    parser.add_argument("--num_tasks", type=int, default=5, help="Number of tasks to evaluate per benchmark dataset")
    parser.add_argument("--supervised", action="store_true", help="Enable SupervisorAgent supervision")
    return parser.parse_args()

def main():
    args = parse_args()
    
    python_bin = sys.executable
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    outputs_dir = os.path.join(project_root, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)
    
    print("=" * 60)
    print(f"SupervisorAgent Reproduction Benchmark Runner")
    print(f"Python Environment: {python_bin}")
    print(f"Tasks per dataset: {args.num_tasks}")
    print(f"Supervision Enabled: {args.supervised}")
    print("=" * 60)
    
    benchmarks = [
        ("GAIA", os.path.join(script_dir, "run_gaia.py"), "gaia"),
        ("GSM-Hard", os.path.join(script_dir, "run_math.py"), "gsm-hard", ["--dataset", "gsm-hard"]),
        ("AIME-2024", os.path.join(script_dir, "run_math.py"), "aime-2024", ["--dataset", "aime-2024"]),
        ("HumanEval", os.path.join(script_dir, "run_code.py"), "humaneval", ["--dataset", "humaneval"]),
        ("MBPP", os.path.join(script_dir, "run_code.py"), "mbpp", ["--dataset", "mbpp"]),
        ("DROP", os.path.join(script_dir, "run_drop.py"), "drop")
    ]
    
    summary_results = []
    import datetime
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    
    for name, script_path, dataset_name, *extra_args_list in benchmarks:
        trial = 1
        while True:
            csv_name = os.path.join(outputs_dir, f"results_{dataset_name}_{date_str}_{trial}.csv")
            if not os.path.exists(csv_name):
                break
            trial += 1
        print(f"\n>>> Running Benchmark: {name}...")
        
        cmd = [
            python_bin,
            script_path,
            "--num_tasks", str(args.num_tasks)
        ]
        if args.supervised:
            cmd.append("--supervised")
            
        if extra_args_list:
            cmd.extend(extra_args_list[0])
            
        print(f"Command: {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True)
            
            # Read results CSV to compute summary metrics
            if os.path.exists(csv_name):
                df = pd.read_csv(csv_name)
                
                # Retrieve metrics based on benchmark column naming conventions
                if "success" in df.columns:
                    acc = df["success"].mean() * 100
                elif "f1_score" in df.columns:
                    acc = df["f1_score"].mean() * 100
                else:
                    acc = 0.0
                    
                mean_lat = df["latency"].mean()
                total_sup_calls = df["supervisor_calls"].sum() if "supervisor_calls" in df.columns else 0
                
                summary_results.append({
                    "Benchmark": name,
                    "Tasks Evaluated": len(df),
                    "Accuracy / F1 (%)": f"{acc:.2f}%",
                    "Mean Latency (s)": f"{mean_lat:.2f}s",
                    "Total Supervisor Interventions": total_sup_calls
                })
            else:
                summary_results.append({
                    "Benchmark": name,
                    "Tasks Evaluated": 0,
                    "Accuracy / F1 (%)": "N/A",
                    "Mean Latency (s)": "N/A",
                    "Total Supervisor Interventions": 0
                })
        except subprocess.CalledProcessError as e:
            print(f"Failed running {name}: {e}")
            summary_results.append({
                "Benchmark": name,
                "Tasks Evaluated": 0,
                "Accuracy / F1 (%)": "ERROR",
                "Mean Latency (s)": "ERROR",
                "Total Supervisor Interventions": 0
            })
            
    print("\n" + "=" * 60)
    print("REPRODUCTION SUMMARY TABLE")
    print("=" * 60)
    summary_df = pd.DataFrame(summary_results)
    print(summary_df.to_string(index=False))
    print("=" * 60)
    
    summary_path = os.path.join(outputs_dir, f"reproduction_summary_{date_str}.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Summary results saved to {summary_path}")

if __name__ == "__main__":
    main()
