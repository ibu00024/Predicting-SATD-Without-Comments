import json
import matplotlib.pyplot as plt
from matplotlib_venn import venn3

def load_predictions(filepath):
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    correct_instances = set()
    total_satd_count = 0
    for item in data:
        if item['actual'] == 1:
            total_satd_count += 1
            if item['actual'] == item['predicted']:
                correct_instances.add(item['instance_id'])
    return correct_instances, total_satd_count

def main():
    codebert_path = 'results/experiments_codebert/20260206_140528/prediction_details.json'
    gpt_path = 'results/experiments_gpt/20260211_080445/prediction_details.json'
    rf_path = 'results/experiments_rf/20260206_095819/prediction_details.json'

    print("Loading data...")
    codebert_correct, codebert_total = load_predictions(codebert_path)
    gpt_correct, gpt_total = load_predictions(gpt_path)
    rf_correct, rf_total = load_predictions(rf_path)

    print(f"CodeBERT correct: {len(codebert_correct)} / {codebert_total} (Total SATD)")
    print(f"GPT correct: {len(gpt_correct)} / {gpt_total} (Total SATD)")
    print(f"RF correct: {len(rf_correct)} / {rf_total} (Total SATD)")

    plt.figure(figsize=(12, 12))
    v = venn3([codebert_correct, gpt_correct, rf_correct], ('SILENT', 'GPT-5.1', 'Random Forest'))
    
    for text in v.set_labels:
        if text:
            text.set_fontsize(24)
    for text in v.subset_labels:
        if text:
            text.set_fontsize(20)

    plt.title("Venn Diagram of Correctly Predicted Instances", fontsize=28)
    
    # output_path = 'results/metric_analysis/venn_diagram.pdf'
    # plt.savefig(output_path)
    # print(f"Venn diagram saved to {output_path}")
    plt.show()

    # Extract independent correctly predicted instances
    codebert_only = list(codebert_correct - gpt_correct - rf_correct)
    gpt_only = list(gpt_correct - codebert_correct - rf_correct)
    rf_only = list(rf_correct - codebert_correct - gpt_correct)

    # unique_predictions = {
    #     "codebert_only": codebert_only,
    #     "gpt_only": gpt_only,
    #     "rf_only": rf_only
    # }

    # unique_output_path = 'results/metric_analysis/unique_correct_predictions.json'
    # with open(unique_output_path, 'w') as f:
    #     json.dump(unique_predictions, f, indent=4)
    # print(f"Unique correct predictions saved to {unique_output_path}")
    print(f"CodeBERT only: {len(codebert_only)}")
    print(f"GPT only: {len(gpt_only)}")
    print(f"RF only: {len(rf_only)}")

if __name__ == "__main__":
    main()
