import argparse
import json
import os
import numpy as np
import sys
import logging
import random
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score, average_precision_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from tqdm import tqdm
import datetime
import time

from data_loader import load_dataset, stratified_sample, get_labels, undersample
from preprocessing import preprocess_methods, normalize_project_metrics
from feature_selection import select_features

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

def setup_logging(log_file="training_rf.log"):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def train_rf(args):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join("experiments_rf", timestamp)
    os.makedirs(output_dir, exist_ok=True)
    
    log_file_path = os.path.join(output_dir, args.log_file)
    logger = setup_logging(log_file_path)
    
    with open(os.path.join(output_dir, "command.txt"), "w") as f:
        f.write(" ".join(sys.argv))
        
    logger.info(f"Output directory created: {output_dir}")
    logger.info(f"Command saved to: {os.path.join(output_dir, 'command.txt')}")

    set_seed(args.seed)
    
    logger.info("Loading dataset...")
    raw_methods = load_dataset(args.dataset_dir)
    
    normalize_project_metrics(raw_methods)
    
    if args.global_undersample:
        logger.info("Applying global undersampling (balancing SATD/Non-SATD)...")
        sampled_methods = undersample(raw_methods, random_state=args.seed, target_classification=args.target_satd_type)
        sampled_labels = get_labels(sampled_methods, target_classification=args.target_satd_type)
        satd_count = sum(sampled_labels)
        logger.info(f"Global undersampling complete. Total methods: {len(sampled_methods)} (SATD: {satd_count}, Non-SATD: {len(sampled_methods) - satd_count})")
    else:
        logger.info(f"Sampling {args.sample_ratio * 100}% of data...")
        sampled_methods = stratified_sample(raw_methods, args.sample_ratio, random_state=args.seed, target_classification=args.target_satd_type)
        sampled_labels = get_labels(sampled_methods, target_classification=args.target_satd_type)
        satd_count = sum(sampled_labels)
        logger.info(f"Sampled {len(sampled_methods)} methods. (SATD: {satd_count}, Non-SATD: {len(sampled_methods) - satd_count})")
    
    logger.info("Preprocessing data...")
    processed_data, mlb_checkstyle, mlb_pmd, feature_names = preprocess_methods(sampled_methods, target_classification=args.target_satd_type)
    
    labels = np.array([d['label'] for d in processed_data])
    
    labels = np.array([d['label'] for d in processed_data])
    
    groups = np.array([d.get('origin_file', 'unknown') for d in processed_data])
    
    if args.cv_strategy == 'lopo':
        logger.info("Using Leave-One-Project-Out Cross Validation")
        cv = LeaveOneGroupOut()
        n_splits = len(np.unique(groups))
        logger.info(f"Number of folds (groups): {n_splits}")
        splits = cv.split(np.zeros(len(labels)), labels, groups=groups)
    else:
        logger.info(f"Using Stratified {args.n_splits}-Fold Cross Validation")
        cv = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
        n_splits = args.n_splits
        splits = cv.split(np.zeros(len(labels)), labels)
    


    
    fold_results = []
    all_detailed_predictions = []
    
    all_fold_train_times = []
    all_fold_eval_times = []
    
    splits_info = {}
    
    for fold, (train_idx, val_idx) in enumerate(splits):
        logger.info(f"\n=== Fold {fold + 1}/{n_splits} ===")
        
        if args.cv_strategy == 'lopo':
             test_projects = np.unique(groups[val_idx])
             logger.info(f"Test Project(s): {test_projects}")
        
        splits_info[f"fold_{fold}"] = {
            "train_idx": train_idx.tolist(),
            "val_idx": val_idx.tolist()
        }
        
        train_data_items = [processed_data[i] for i in train_idx]
        val_data_items = [processed_data[i] for i in val_idx]
        
        train_labels = labels[train_idx]
        val_labels = labels[val_idx]
        
        val_ids = [d['instance_id'] for d in val_data_items]
        
        train_num = np.array([d['raw_numerical'] for d in train_data_items])
        val_num = np.array([d['raw_numerical'] for d in val_data_items])
        
        train_num_scaled = np.array(train_num)
        val_num_scaled = np.array(val_num)
        
        train_cat = np.array([d['categorical_vector'] for d in train_data_items])
        val_cat = np.array([d['categorical_vector'] for d in val_data_items])
        
        X_train = np.hstack((train_num_scaled, train_cat))
        X_val = np.hstack((val_num_scaled, val_cat))
        
        logger.info("Selecting features...")
        selected_indices = select_features(X_train, train_labels)
        logger.info(f"Selected {len(selected_indices)} features out of {X_train.shape[1]}")
        
        X_train_selected = X_train[:, selected_indices]
        X_val_selected = X_val[:, selected_indices]
        
        selected_feature_names = [feature_names[i] for i in selected_indices]
        with open(os.path.join(output_dir, f"selected_features_fold_{fold+1}.json"), "w") as f:
            json.dump(selected_feature_names, f, indent=4)
            
        logger.info(f"Applying sampling strategy: {args.sampling_strategy}")
        
        if args.sampling_strategy == 'smote':
            sampler = SMOTE(random_state=args.seed + fold)
            X_train_resampled, y_train_resampled = sampler.fit_resample(X_train_selected, train_labels)
        elif args.sampling_strategy == 'undersample':
            sampler = RandomUnderSampler(random_state=args.seed + fold)
            X_train_resampled, y_train_resampled = sampler.fit_resample(X_train_selected, train_labels)
        else:
            # None
            X_train_resampled, y_train_resampled = X_train_selected, train_labels
            
        logger.info(f"Training data shape after sampling: {X_train_resampled.shape}")
        
        logger.info("Training Random Forest...")
        rf = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=args.seed,
            n_jobs=-1
        )

        
        start_train = time.time()
        rf.fit(X_train_resampled, y_train_resampled)
        end_train = time.time()
        
        fold_train_time = end_train - start_train

        importances = rf.feature_importances_
        feature_importance_list = []
        for name, importance in zip(selected_feature_names, importances):
            feature_importance_list.append({
                "feature": name,
                "importance": float(importance)
            })
        
        feature_importance_list.sort(key=lambda x: x["importance"], reverse=True)
        
        with open(os.path.join(output_dir, f"feature_importances_fold_{fold+1}.json"), "w") as f:
            json.dump(feature_importance_list, f, indent=4)
        
        # --- Evaluation ---

        start_eval = time.time()
        val_probs = rf.predict_proba(X_val_selected)[:, 1]
        val_preds = (val_probs > 0.5).astype(int)
        
        val_acc = accuracy_score(val_labels, val_preds)
        val_prec = precision_score(val_labels, val_preds, zero_division=0)
        val_rec = recall_score(val_labels, val_preds, zero_division=0)
        val_f1 = f1_score(val_labels, val_preds, zero_division=0)
        val_mcc = matthews_corrcoef(val_labels, val_preds)
        try:
            val_auc = roc_auc_score(val_labels, val_probs)
        except ValueError:
            val_auc = 0.0
            
        val_pr_auc = average_precision_score(val_labels, val_probs)
        
        tn, fp, fn, tp = confusion_matrix(val_labels, val_preds).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        val_g_mean = np.sqrt(val_rec * specificity)

        end_eval = time.time()
        fold_eval_time = end_eval - start_eval

        logger.info(f"Fold {fold+1}: Acc={val_acc:.4f}, F1={val_f1:.4f}, MCC={val_mcc:.4f}, AUC={val_auc:.4f}, PR-AUC={val_pr_auc:.4f}, G-mean={val_g_mean:.4f}")
        logger.info(f"Fold {fold+1} Training Time: {fold_train_time:.2f}s, Evaluation Time: {fold_eval_time:.2f}s")
        
        all_fold_train_times.append(fold_train_time)
        all_fold_eval_times.append(fold_eval_time)
        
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
        
        for i in range(len(val_ids)):
            all_detailed_predictions.append({
                "instance_id": val_ids[i],
                "actual": int(val_labels[i]),
                "predicted": int(val_preds[i]),
                "probability": float(val_probs[i]),
                "fold": fold + 1
            })
        
    splits_file = os.path.join(output_dir, "data_splits.json")
    with open(splits_file, "w") as f:
        json.dump(splits_info, f)
        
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
    
    avg_train_time = np.mean(all_fold_train_times)
    avg_eval_time = np.mean(all_fold_eval_times)
    logger.info(f"Average Training Time: {avg_train_time:.2f}s")
    logger.info(f"Average Evaluation Time: {avg_eval_time:.2f}s")
    
    final_results = {
        "fold_results": fold_results,
        "average_metrics": {
            "accuracy": avg_acc,
            "precision": avg_prec,
            "recall": avg_rec,
            "f1": avg_f1,
            "mcc": avg_mcc,
            "auc": avg_auc,
            "pr_auc": avg_pr_auc,
            "g_mean": avg_g_mean,
            "training_time": avg_train_time,
            "evaluation_time": avg_eval_time
        }
    }
    
    with open(os.path.join(output_dir, "evaluation_results.json"), "w") as f:
        json.dump(final_results, f, indent=4)
        
    with open(os.path.join(output_dir, "prediction_details.json"), "w") as f:
        json.dump(all_detailed_predictions, f, indent=4)
    logger.info(f"Detailed predictions saved to prediction_details.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="dataset", help="Path to dataset directory")
    parser.add_argument("--sample_ratio", type=float, default=1, help="Ratio of data to use (0.0 - 1.0)")
    parser.add_argument("--n_splits", type=int, default=10, help="Number of CV folds")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log_file", type=str, default="training_rf.log", help="Path to log file")
    parser.add_argument("--n_estimators", type=int, default=100, help="Number of trees in RF")
    parser.add_argument("--max_depth", type=int, default=None, help="Max depth of trees")
    parser.add_argument("--sampling_strategy", type=str, choices=['smote', 'undersample', 'none'], default='none', help="Sampling strategy for training data")
    parser.add_argument("--global_undersample", action="store_true", help="Apply undersampling to entire dataset (replaces stratified sampling)")
    parser.add_argument("--target_satd_type", type=str, default=None, help="Specific SATD classification to target (e.g., DESIGN). Others will be treated as Non-SATD.")
    parser.add_argument("--cv_strategy", type=str, default="kfold", choices=["kfold", "lopo"], help="Cross-validation strategy: 'kfold' or 'lopo' (Leave-One-Project-Out)")

    args = parser.parse_args()
    train_rf(args)
