import argparse
import json
import os
import numpy as np
import sys
import logging
import random
import time
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef
from tqdm import tqdm
import datetime
from tenacity import retry, stop_after_attempt, wait_random_exponential

try:
    from openai import OpenAI
except ImportError:
    print("Error: 'openai' library not found. Please install it via 'pip install openai'.")
    sys.exit(1)

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min, accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score, average_precision_score, confusion_matrix
from feature_selection import select_features
from preprocessing import preprocess_methods
from data_loader import load_dataset, stratified_sample, get_labels, undersample

try:
    import torch
    from transformers import RobertaTokenizer, RobertaModel
except ImportError:
    print("Error: 'torch' or 'transformers' library not found. Please install them.")
    sys.exit(1)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def setup_logging(log_file="predict_gpt.log"):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def load_codebert(device):
    tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")
    model = RobertaModel.from_pretrained("microsoft/codebert-base")
    model.to(device)
    model.eval()
    return tokenizer, model

def get_code_embeddings(methods, tokenizer, model, device, batch_size=32):
    embeddings = []
    source_codes = [m['source_code'] for m in methods]
    
    for i in range(0, len(source_codes), batch_size):
        batch_codes = source_codes[i:i+batch_size]
        inputs = tokenizer(batch_codes, padding=True, truncation=True, max_length=512, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
            # Use CLS token embedding (first token)
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.extend(cls_embeddings)
            
    return np.array(embeddings)

def format_selected_metrics(method_data, selected_indices, feature_names):
    metrics_parts = []
    
    for idx in selected_indices:
        feat_name = feature_names[idx]
        
        if idx < 10:
            val = method_data['raw_numerical'][idx]
            metrics_parts.append(f"{feat_name}: {val}")
        else:
            cat_idx = idx - 10
            if method_data['categorical_vector'][cat_idx] == 1:
                metrics_parts.append(f"{feat_name}: Detected")
                
    return "\n".join([f"- {m}" for m in metrics_parts])

def construct_prompt(target_method, few_shot_examples, selected_indices, feature_names, source_code_only=False):
    system_message = "You are an expert software engineer specializing in Technical Debt identification. Your task is to analyze a Java method and determine if it contains Self-Admitted Technical Debt (SATD). SATD refers to self-admitted technical debt, where developers explicitly admit to temporary or suboptimal solutions in their comments."
    
    user_message = "Here are some examples:\n\n"
    
    for ex in few_shot_examples:
        label_str = "1" if ex['label'] == 1 else "0"
        metrics_str = format_selected_metrics(ex, selected_indices, feature_names)
        user_message += f"Source Code:\n```java\n{ex['source_code']}\n```\n"
        if not source_code_only:
            user_message += f"Metrics:\n{metrics_str}\n"
        user_message += f"Classification: {label_str}\n\n"
        
    user_message += "Now, classify the following method:\n"
    user_message += f"Source Code:\n```java\n{target_method['source_code']}\n```\n"
    if not source_code_only:
        user_message += f"Metrics:\n{format_selected_metrics(target_method, selected_indices, feature_names)}\n"
    user_message += "Classification (Respond with exactly one digit: '1' for SATD or '0' for Non-SATD. Do not include any other text):"
    
    return system_message, user_message

@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def call_gpt_api(client, model, system_message, user_message):
    try:
        if model == "gpt-5.1":
            # Use new API for GPT-5.1
            response = client.responses.create(
                model=model,
                input=f"{system_message}\n\n{user_message}",
                reasoning={ "effort": "medium" },
                text={ "verbosity": "low" }
            )
            return response.output_text
        else:
            # other models
            token_param = "max_completion_tokens" if model.startswith(("o1-", "gpt-5")) else "max_tokens"
            
            kwargs = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_message}
                ],
                "temperature": 0.0, # Deterministic
                token_param: 10
            }
            
            response = client.chat.completions.create(**kwargs)
            return response.choices[0].message.content.strip()

    except Exception as e:
        logging.error(f"API Call Failed: {e}")
        raise e

def predict_gpt(args):
    # API Key Setup
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OpenAI API Key not found. Set OPENAI_API_KEY env var or pass --api_key.")
        sys.exit(1)
        
    client = OpenAI(api_key=api_key)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join("experiments_gpt", timestamp)
    os.makedirs(output_dir, exist_ok=True)
    
    logger = setup_logging(os.path.join(output_dir, args.log_file))
    
    with open(os.path.join(output_dir, "command.txt"), "w") as f:
        f.write(" ".join(sys.argv))

    set_seed(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Loading CodeBERT model on {device}...")
    tokenizer, model = load_codebert(device)

    logger.info("Loading dataset...")
    raw_methods = load_dataset(args.dataset_dir)
    
    if args.global_undersample:
        logger.info("Applying global undersampling...")
        sampled_methods = undersample(raw_methods, random_state=args.seed, target_classification=args.target_satd_type)
    else:
        logger.info(f"Sampling {args.sample_ratio * 100}% of data...")
        sampled_methods = stratified_sample(raw_methods, args.sample_ratio, random_state=args.seed, target_classification=args.target_satd_type)
        
    sampled_labels = get_labels(sampled_methods, target_classification=args.target_satd_type)
    satd_count = sum(sampled_labels)
    logger.info(f"Sampled {len(sampled_methods)} methods. (SATD: {satd_count}, Non-SATD: {len(sampled_methods) - satd_count})")
    
    logger.info("Preprocessing data...")
    processed_data, _, _, feature_names = preprocess_methods(sampled_methods, target_classification=args.target_satd_type)
    
    labels = np.array([d['label'] for d in processed_data])
    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    
    fold_results = []
    all_predictions = [] # Store all predictions for detailed analysis
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        if fold + 1 < args.start_fold:
            continue
            
        logger.info(f"\n=== Fold {fold + 1}/{args.n_splits} ===")
        
        train_data_items = [processed_data[i] for i in train_idx]
        val_data_items = [processed_data[i] for i in val_idx]
        
        train_labels = labels[train_idx]
        
        train_num = np.array([d['raw_numerical'] for d in train_data_items])
        scaler = StandardScaler()
        train_num_scaled = scaler.fit_transform(train_num)
        train_num_scaled = np.nan_to_num(train_num_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        
        train_cat = np.array([d['categorical_vector'] for d in train_data_items])
        X_train = np.hstack((train_num_scaled, train_cat))
        
        logger.info("Selecting features...")
        selected_indices = select_features(X_train, train_labels)
        logger.info(f"Selected {len(selected_indices)} features out of {X_train.shape[1]}")
        
        selected_feature_names = [feature_names[i] for i in selected_indices]
        with open(os.path.join(output_dir, f"selected_features_fold_{fold+1}.json"), "w") as f:
            json.dump(selected_feature_names, f, indent=4)
            
        logger.info("Generating embeddings and performing K-Means clustering for few-shot selection...")
        
        train_satd_indices = [i for i, d in enumerate(train_data_items) if d['label'] == 1]
        train_nonsatd_indices = [i for i, d in enumerate(train_data_items) if d['label'] == 0]
        
        train_embeddings = get_code_embeddings(train_data_items, tokenizer, model, device)
        
        X_train_selected = X_train[:, selected_indices]
        
        scaler_emb = StandardScaler()
        train_embeddings_scaled = scaler_emb.fit_transform(train_embeddings)
        
        X_train_combined = np.hstack((X_train_selected, train_embeddings_scaled))
        
        def select_representative_samples(indices, n_samples):
            if len(indices) == 0:
                return []
            if len(indices) <= n_samples:
                return [train_data_items[i] for i in indices]
            
            X_subset = X_train_combined[indices]
            kmeans = KMeans(n_clusters=n_samples, random_state=args.seed, n_init=10)
            kmeans.fit(X_subset)
            
            closest_indices, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, X_subset)
            
            selected_original_indices = [indices[i] for i in closest_indices]
            return [train_data_items[i] for i in selected_original_indices]

        n_shots = args.n_shots
        n_satd_shots = n_shots // 2
        n_nonsatd_shots = n_shots - n_satd_shots
        
        shots_satd = select_representative_samples(train_satd_indices, n_satd_shots)
        shots_nonsatd = select_representative_samples(train_nonsatd_indices, n_nonsatd_shots)
        
        shots = shots_satd + shots_nonsatd
        random.shuffle(shots)
        
        val_preds = []
        val_labels_fold = []
        
        for i, target_item in enumerate(tqdm(val_data_items, desc=f"Fold {fold+1} Prediction")):
            system_msg, user_msg = construct_prompt(target_item, shots, selected_indices, feature_names, args.source_code_only)
            
            prompt_file = os.path.join(output_dir, f"prompts_fold_{fold+1}.txt")
            with open(prompt_file, "a") as pf:
                pf.write(f"--- Prediction {i+1} ---\n")
                pf.write(f"System: {system_msg}\n")
                pf.write(f"User: {user_msg}\n")
                pf.write("\n" + "="*50 + "\n\n")
            
            try:
                prediction_text = call_gpt_api(client, args.model, system_msg, user_msg)
                
                if "1" in prediction_text:
                    pred_label = 1
                elif "0" in prediction_text:
                    pred_label = 0
                else:
                    logger.warning(f"Unclear response: {prediction_text}. Defaulting to 0.")
                    pred_label = 0
                    
                val_preds.append(pred_label)
                val_labels_fold.append(target_item['label'])
                
                all_predictions.append({
                    "instance_id": target_item.get('instance_id', 'unknown'),
                    "actual": int(target_item['label']),
                    "predicted": pred_label,
                    "probability": None,
                    "fold": fold + 1
                })
                
            except Exception as e:
                logger.error(f"API Call failed: {e}")
                val_preds.append(0)
                val_labels_fold.append(target_item['label'])

        val_acc = accuracy_score(val_labels_fold, val_preds)
        val_prec = precision_score(val_labels_fold, val_preds, zero_division=0)
        val_rec = recall_score(val_labels_fold, val_preds, zero_division=0)
        val_f1 = f1_score(val_labels_fold, val_preds, zero_division=0)
        val_mcc = matthews_corrcoef(val_labels_fold, val_preds)
        try:
            val_auc = roc_auc_score(val_labels_fold, val_preds)
        except ValueError:
            val_auc = 0.0
        
        val_pr_auc = average_precision_score(val_labels_fold, val_preds)
        
        tn, fp, fn, tp = confusion_matrix(val_labels_fold, val_preds).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        val_g_mean = np.sqrt(val_rec * specificity)

        logger.info(f"Fold {fold+1}: Acc={val_acc:.4f}, Prec={val_prec:.4f}, Rec={val_rec:.4f}, F1={val_f1:.4f}, MCC={val_mcc:.4f}, AUC={val_auc:.4f}, PR-AUC={val_pr_auc:.4f}, G-mean={val_g_mean:.4f}")
        
        fold_results.append({
            "fold": fold + 1,
            "accuracy": val_acc,
            "precision": val_prec,
            "recall": val_rec,
            "f1": val_f1,
            "mcc": val_mcc,
            "auc": val_auc,
            "pr_auc": val_pr_auc,
            "g_mean": val_g_mean,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        })
        
        # Save detailed predictions incrementally
        with open(os.path.join(output_dir, "prediction_details.json"), "w") as f:
            json.dump(all_predictions, f, indent=4)
        
        with open(os.path.join(output_dir, "evaluation_results.json"), "w") as f:
            json.dump(fold_results, f, indent=4)
            
        logger.info(f"Fold {fold+1} results saved.")
        
    with open(os.path.join(output_dir, "prediction_details.json"), "w") as f:
        json.dump(all_predictions, f, indent=4)
        
    logger.info("\n=== Final Results ===")
    avg_acc = np.mean([r['accuracy'] for r in fold_results])
    avg_prec = np.mean([r['precision'] for r in fold_results])
    avg_rec = np.mean([r['recall'] for r in fold_results])
    avg_f1 = np.mean([r['f1'] for r in fold_results])
    avg_mcc = np.mean([r['mcc'] for r in fold_results])
    avg_auc = np.mean([r['auc'] for r in fold_results])
    avg_pr_auc = np.mean([r['pr_auc'] for r in fold_results])
    avg_g_mean = np.mean([r['g_mean'] for r in fold_results])
    
    logger.info(f"Average Accuracy: {avg_acc:.4f}")
    logger.info(f"Average Precision: {avg_prec:.4f}")
    logger.info(f"Average Recall: {avg_rec:.4f}")
    logger.info(f"Average F1: {avg_f1:.4f}")
    logger.info(f"Average MCC: {avg_mcc:.4f}")
    logger.info(f"Average AUC: {avg_auc:.4f}")
    logger.info(f"Average PR-AUC: {avg_pr_auc:.4f}")
    logger.info(f"Average G-mean: {avg_g_mean:.4f}")
    
    with open(os.path.join(output_dir, "evaluation_results.json"), "w") as f:
        json.dump(fold_results, f, indent=4)
        
    with open(os.path.join(output_dir, "prediction_details.json"), "w") as f:
        json.dump(all_predictions, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="dataset", help="Path to dataset directory")
    parser.add_argument("--sample_ratio", type=float, default=1, help="Ratio of data to use")
    parser.add_argument("--n_splits", type=int, default=10, help="Number of CV folds")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for embeddings")
    parser.add_argument("--start_fold", type=int, default=1, help="Fold to start from (1-indexed)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log_file", type=str, default="predict_gpt.log", help="Log file name")
    parser.add_argument("--api_key", type=str, help="OpenAI API Key")
    parser.add_argument("--model", type=str, default="gpt-3.5-turbo", help="OpenAI Model ID")
    parser.add_argument("--n_shots", type=int, default=2, help="Number of few-shot examples")
    parser.add_argument("--global_undersample", action="store_true", help="Apply global undersampling")
    parser.add_argument("--target_satd_type", type=str, default=None, help="Target SATD type (e.g., DESIGN)")
    parser.add_argument("--source_code_only", action="store_true", help="If set, prompts will only contain source code and exclude metrics.")
    
    args = parser.parse_args()
    predict_gpt(args)
