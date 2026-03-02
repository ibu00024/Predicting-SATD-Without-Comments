import json
import os
import matplotlib.pyplot as plt
import numpy as np

def load_unique_predictions(filepath):
    with open(filepath, 'r') as f:
        return json.load(f)

def get_metrics_for_instances(instance_ids, dataset_dir):
    files_to_indices = {}
    for instance_id in instance_ids:
        filename, idx_str = instance_id.split('#')
        if filename not in files_to_indices:
            files_to_indices[filename] = []
        files_to_indices[filename].append(int(idx_str))
    
    metrics_data = {
        'commentNbr': [],
        'declarationNbr': [],
        'cyclomaticComplexity': [],
        'statementNbr': [],
        'readability': [],
        'loc': []
    }
    
    for filename, indices in files_to_indices.items():
        filepath = os.path.join(dataset_dir, filename)
        if not os.path.exists(filepath):
            print(f"Warning: File {filepath} not found.")
            continue
            
        with open(filepath, 'r') as f:
            data = json.load(f)
            
        for idx in indices:
            if idx < len(data):
                item = data[idx]
                for metric in metrics_data:
                    metrics_data[metric].append(item.get(metric, 0))
            else:
                print(f"Warning: Index {idx} out of bounds for {filename}")

    return metrics_data

def main():
    unique_preds_path = 'results/metric_analysis/unique_correct_predictions.json'
    dataset_dir = 'dataset'
    
    output_dir = 'results/metric_analysis'
    os.makedirs(output_dir, exist_ok=True)
    
    metrics_to_plot = [
        'commentNbr',
        'declarationNbr',
        'cyclomaticComplexity',
        'statementNbr',
        'readability',
        'loc'
    ]
    
    metric_display_names = {
        'commentNbr': 'Number of Comments',
        'declarationNbr': 'Number of Declarations',
        'cyclomaticComplexity': 'Cyclomatic Complexity',
        'statementNbr': 'Number of Statements',
        'readability': 'Readability',
        'loc': 'Lines of Code (LOC)'
    }
    
    print("Loading unique predictions...")
    unique_preds = load_unique_predictions(unique_preds_path)
    
    models = ['codebert_only', 'rf_only', 'gpt_only']
    model_labels = ['SILENT', 'Random Forest', 'GPT-5.1']
    colors = ['lightblue', 'lightpink', 'lightgreen']
    
    plot_data = {metric: [] for metric in metrics_to_plot}
    
    for model in models:
        print(f"Processing {model}...")
        instance_ids = unique_preds.get(model, [])
        metrics = get_metrics_for_instances(instance_ids, dataset_dir)
        
        for metric in metrics_to_plot:
            plot_data[metric].append(metrics[metric])
            
    print("Generating boxplots...")
    
    for metric in metrics_to_plot:
        data = plot_data[metric]
        display_name = metric_display_names.get(metric, metric)
        
        plt.figure(figsize=(8, 8))
        bplot = plt.boxplot(data, patch_artist=True, labels=model_labels, showfliers=False)
        
        for patch, color in zip(bplot['boxes'], colors):
            patch.set_facecolor(color)
            
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.ylabel(display_name, fontsize=28)
        plt.xticks(rotation=0, fontsize=26)
        plt.yticks(fontsize=24)
        
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'boxplot_{metric}.pdf')
        plt.savefig(output_path)
        print(f"Boxplot saved to {output_path}")
        plt.close()

    # print("Generating combined boxplot...")
    # fig, axes = plt.subplots(2, 3, figsize=(20, 15))
    # axes = axes.flatten()
    
    # for idx, metric in enumerate(metrics_to_plot):
    #     ax = axes[idx]
    #     data = plot_data[metric]
    #     display_name = metric_display_names.get(metric, metric)
        
    #     bplot = ax.boxplot(data, patch_artist=True, labels=model_labels, showfliers=False)
        
    #     for patch, color in zip(bplot['boxes'], colors):
    #         patch.set_facecolor(color)
            
    #     ax.grid(True, linestyle='--', alpha=0.7)
    #     ax.set_ylabel(display_name, fontsize=18)
    #     ax.tick_params(axis='x', labelsize=16)
    #     ax.tick_params(axis='y', labelsize=16)
        
    # plt.tight_layout()
    # combined_output_path = os.path.join(output_dir, 'metric_boxplots_combined.pdf')
    # plt.savefig(combined_output_path)
    # print(f"Combined boxplot saved to {combined_output_path}")
    plt.close()

    stats_output_path = os.path.join(output_dir, 'metric_statistics.txt')
    from scipy import stats
    
    with open(stats_output_path, 'w') as f:
        for metric in metrics_to_plot:
            display_name = metric_display_names.get(metric, metric)
            f.write(f"--- Statistics for {display_name} ({metric}) ---\n")
            
            groups = []
            
            for i, model in enumerate(models):
                data = plot_data[metric][i]
                groups.append(data)
                
                mean_val = np.mean(data)
                median_val = np.median(data)
                std_val = np.std(data)
                
                f.write(f"{model_labels[i]}:\n")
                f.write(f"  Mean: {mean_val:.4f}\n")
                f.write(f"  Median: {median_val:.4f}\n")
                f.write(f"  Std: {std_val:.4f}\n")
            
            if len(groups) > 1:
                try:
                    h_stat, p_val = stats.kruskal(*groups)
                    f.write(f"\nKruskal-Wallis H-test:\n")
                    f.write(f"  H-statistic: {h_stat:.4f}\n")
                    f.write(f"  p-value: {p_val:.4e}\n")
                    if p_val < 0.05:
                        f.write("  Result: Significant difference (p < 0.05)\n")
                    else:
                        f.write("  Result: No significant difference (p >= 0.05)\n")
                except ValueError as e:
                     f.write(f"\nKruskal-Wallis H-test failed: {e}\n")
            
            if len(groups) > 1:
                try:
                    import scikit_posthocs as sp
                    import pandas as pd
                    
                    val_col = 'value'
                    group_col = 'group'
                    
                    all_data = []
                    all_groups = []
                    
                    for i, model_name in enumerate(model_labels):
                         all_data.extend(groups[i])
                         all_groups.extend([model_name] * len(groups[i]))
                         
                    df = pd.DataFrame({val_col: all_data, group_col: all_groups})
                    
                    p_values = sp.posthoc_dunn(df, val_col=val_col, group_col=group_col, p_adjust='bonferroni')
                    
                    f.write(f"\nPairwise Dunn's Test (Bonferroni correction):\n")
                    
                    import itertools
                    for (i, j) in itertools.combinations(range(len(models)), 2):
                        model_a = model_labels[i]
                        model_b = model_labels[j]
                        
                        p_val = p_values.loc[model_a, model_b]
                        
                        f.write(f"  {model_a} vs {model_b}:\n")
                        f.write(f"    p-value: {p_val:.4e}\n")
                        if p_val < 0.05:
                            f.write("    Result: Significant difference (p_adj < 0.05)\n")
                        else:
                            f.write("    Result: No significant difference (p_adj >= 0.05)\n")

                except ImportError:
                    f.write("\nError: scikit-posthocs not installed. Cannot perform Dunn's Test.\n")
                except Exception as e:
                    f.write(f"\nDunn's Test failed: {e}\n")

            f.write("\n")
            
    print(f"Statistics saved to {stats_output_path}")

if __name__ == "__main__":
    main()
