import os
import pandas as pd
import numpy as np

def compute_and_save_mean_std(csv_path, output_txt_path):
    if not os.path.exists(csv_path):
        print(f"[Error] CSV file not found at: {csv_path}")
        return
        
    df = pd.read_csv(csv_path)
    print("--- Loaded Data Preview ---")
    print(df.head())
    print("-" * 30)
    
    # Target tracking metrics
    target_metrics = ['IDF1', 'MOTA', 'MT', 'ML', 'FP', 'FN', 'IDSW', 'HOTA', 'DetA', 'AssA']
    metrics = [m for m in target_metrics if m in df.columns]
    
    if not metrics:
        print("[Error] None of the target tracking metrics were found in the CSV columns.")
        return

    # Check if a split or dataset column exists
    split_col = None
    for col in ['split', 'dataset', 'subset']:
        if col in df.columns:
            split_col = col
            break

    report_lines = []
    report_lines.append("="*60)
    report_lines.append(" MULTI-SEED STATISTICAL SUMMARY (Mean ± Std Dev)")
    report_lines.append("="*60)

    if split_col:
        grouped = df.groupby(split_col)[metrics]
        mean_df = grouped.mean()
        std_df = grouped.std(ddof=1) # Sample standard deviation across 3 seeds
        
        for split_name in mean_df.index:
            split_header = f"\n[ Split: {split_name} ]"
            print(split_header)
            report_lines.append(split_header)
            for m in metrics:
                mean_val = mean_df.loc[split_name, m]
                std_val = std_df.loc[split_name, m]
                if m in ['MT', 'ML', 'FP', 'FN', 'IDSW']:
                    line = f"  {m:<6} : {mean_val:.1f} ± {std_val:.1f}"
                else:
                    line = f"  {m:<6} : {mean_val:.2f} ± {std_val:.2f}"
                print(line)
                report_lines.append(line)
    else:
        mean_vals = df[metrics].mean()
        std_vals = df[metrics].std(ddof=1)
        for m in metrics:
            mean_val = mean_vals[m]
            std_val = std_vals[m]
            if m in ['MT', 'ML', 'FP', 'FN', 'IDSW']:
                line = f"  {m:<6} : {mean_val:.1f} ± {std_val:.1f}"
            else:
                line = f"  {m:<6} : {mean_val:.2f} ± {std_val:.2f}"
            print(line)
            report_lines.append(line)
            
    report_lines.append("="*60)
    
    # Ensure directory exists and write to file
    os.makedirs(os.path.dirname(output_txt_path), exist_ok=True)
    with open(output_txt_path, 'w') as f:
        f.write("\n".join(report_lines) + "\n")
        
    print(f"\n[Success] Results successfully saved to: {output_txt_path}")

if __name__ == '__main__':
    csv_file = '/home/nccs/GithubClones/Trackformer_forked/trackformer/results/egoapptracker_stddev.csv'
    output_file = '/home/nccs/GithubClones/Trackformer_forked/trackformer/results/mean_stddev_results.txt'
    compute_and_save_mean_std(csv_file, output_file)


