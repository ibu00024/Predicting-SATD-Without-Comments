import argparse
import json
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score, average_precision_score, confusion_matrix
from torch.optim import AdamW
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
import datetime
import datetime
import time
import sys
import random
import logging
import gc

from data_loader import load_dataset, stratified_sample, get_labels, undersample
from preprocessing import preprocess_methods, normalize_project_metrics
from feature_selection import select_features
from model import SATDDataset, FocalLoss
from model_llama import SATDLlamaModel

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def setup_logging(log_file="training_llama.log"):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def train(args):
    set_seed(args.seed)

    
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    start_fold = 0
    start_epoch = 0
    
    if args.resume_dir:
        if os.path.isdir(args.resume_dir):
            output_dir = args.resume_dir
            logger = setup_logging(os.path.join(output_dir, "training_llama_resume.log"))
            logger.info(f"Resuming from directory: {output_dir}")
            
            ckpt_path = os.path.join(output_dir, "checkpoint_latest.pt")
            if os.path.exists(ckpt_path):
                logger.info(f"Loading checkpoint from {ckpt_path}")
                checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
                
                last_fold = checkpoint['fold']
                last_epoch = checkpoint['epoch']
                
                if last_epoch >= args.epochs - 1:
                    start_fold = last_fold + 1
                    start_epoch = 0
                else:
                    start_fold = last_fold
                    start_epoch = last_epoch + 1
                    
                fold_results = checkpoint.get('fold_results', [])
                all_detailed_predictions = checkpoint.get('all_detailed_predictions', [])
                
                logger.info(f"Resuming training at Fold {start_fold + 1}, Epoch {start_epoch + 1}")
            else:
                logger.warning(f"No checkpoint found in {args.resume_dir}. Starting fresh in this directory.")
        else:
             raise ValueError(f"Resume directory provided but does not exist: {args.resume_dir}")
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join("experiments_llama", timestamp)
        os.makedirs(output_dir, exist_ok=True)
        
        log_file_path = os.path.join(output_dir, args.log_file)
        logger = setup_logging(log_file_path)
        
        with open(os.path.join(output_dir, "command.txt"), "w") as f:
            f.write(" ".join(sys.argv))
            
        logger.info(f"Output directory created: {output_dir}")
        logger.info(f"Command saved to: {os.path.join(output_dir, 'command.txt')}")

    logger.info(f"Using device: {device}")

    torch.autograd.set_detect_anomaly(True) 
    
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
    
    labels = [d['label'] for d in processed_data]
    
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
    
    logger.info(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info(f"Set pad_token to eos_token: {tokenizer.pad_token}")
    
    if not args.resume_dir:
        fold_results = []
        all_detailed_predictions = []
    
    all_fold_train_times = []
    all_fold_eval_times = []
    
    splits_info = {}
    
    for fold, (train_idx, val_idx) in enumerate(splits):
        # --- Checkpoint Skip Logic ---
        if fold < start_fold:
            logger.info(f"Skipping Fold {fold + 1} (Already completed)")
            continue
            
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
        
        train_num_scaled = np.array([d['raw_numerical'] for d in train_data_items])
        val_num_scaled = np.array([d['raw_numerical'] for d in val_data_items])
        
        train_metrics_full = []
        for i in range(len(train_data_items)):
            train_metrics_full.append(np.concatenate([train_num_scaled[i], train_data_items[i]['categorical_vector']]))
        train_metrics_full = np.array(train_metrics_full)
        
        train_labels = np.array([d['label'] for d in train_data_items])
        
        selected_indices = select_features(train_metrics_full, train_labels)
        logger.info(f"Selected {len(selected_indices)} features out of {train_metrics_full.shape[1]}")
        
        selected_feature_names = [feature_names[i] for i in selected_indices]
        with open(os.path.join(output_dir, f"selected_features_fold_{fold+1}.json"), "w") as f:
            json.dump(selected_feature_names, f, indent=4)
        
        train_data = []
        for i, d in enumerate(train_data_items):
            new_d = d.copy()
            full_vector = np.concatenate([train_num_scaled[i], d['categorical_vector']])
            new_d['metrics_vector'] = full_vector[selected_indices]
            train_data.append(new_d)
            
        val_data = []
        for i, d in enumerate(val_data_items):
            new_d = d.copy()
            full_vector = np.concatenate([val_num_scaled[i], d['categorical_vector']])
            new_d['metrics_vector'] = full_vector[selected_indices]
            val_data.append(new_d)
            
        metrics_dim = len(train_data[0]['metrics_vector'])
        
        if args.auto_alpha:
            train_labels_tensor = torch.tensor(train_labels, dtype=torch.float)
            n_pos = train_labels_tensor.sum().item()
            n_neg = len(train_labels_tensor) - n_pos
            current_alpha = n_neg / (n_pos + n_neg)
            logger.info(f"Auto-calculated Alpha: {current_alpha:.4f}")
        else:
            current_alpha = args.alpha
            if args.undersample or args.global_undersample:
                current_alpha = 0.5
                logger.info(f"Undersampling enabled: Alpha set to {current_alpha}")
            else:
                 logger.info(f"Using Manual Alpha: {current_alpha}")

        if args.undersample:
            train_satd = [d for d in train_data if d['label'] == 1]
            train_non_satd = [d for d in train_data if d['label'] == 0]
            
            n_minority = len(train_satd)
            if n_minority > 0 and len(train_non_satd) > n_minority:
                random.seed(args.seed + fold)
                train_non_satd_sampled = random.sample(train_non_satd, n_minority)
                train_data = train_satd + train_non_satd_sampled
                random.shuffle(train_data)
                logger.info(f"Undersampled training data: {len(train_data)} samples")
                
                if args.auto_alpha:
                     current_alpha = 0.5
                     logger.info(f"Auto-Alpha updated to 0.5 due to undersampling.")

        train_dataset = SATDDataset(train_data, tokenizer, max_len=args.max_len)
        val_dataset = SATDDataset(val_data, tokenizer, max_len=args.max_len)
        
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
        
        # Model
        model = SATDLlamaModel(
            metrics_dim=metrics_dim, 
            model_name=args.model_name,
            hidden_dim=args.hidden_dim, 
            input_mode=args.input_mode,
            freeze_backbone=args.freeze_backbone,
            use_lora=args.use_lora
        ).to(device)
        
        logger.info(f"Model initialized: {args.model_name}, Input Mode: {args.input_mode}, Freeze Backbone: {args.freeze_backbone}, Use LoRA: {args.use_lora}")
        
        if args.loss == "ce":
            criterion = torch.nn.BCEWithLogitsLoss()
            logger.info("Using Cross Entropy Loss")
        else:
            criterion = FocalLoss(alpha=current_alpha, gamma=args.gamma)
            logger.info(f"Using Focal Loss (alpha={current_alpha}, gamma={args.gamma})")
            
        optimizer = AdamW(model.parameters(), lr=args.lr)
        
        total_steps = len(train_loader) * args.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
        
        # --- Resume Model/Optimizer State if inside the interrupted fold ---
        if args.resume_dir and fold == start_fold and start_epoch > 0:
            ckpt_path = os.path.join(output_dir, "checkpoint_latest.pt")
            if os.path.exists(ckpt_path):
                checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
                model.load_state_dict(checkpoint['model_state'])
                optimizer.load_state_dict(checkpoint['optimizer_state'])
                scheduler.load_state_dict(checkpoint['scheduler_state'])
                
                # Restore best metrics for this fold to allow proper comparison
                best_val_f1 = checkpoint.get('best_val_f1', -1.0)
                best_val_auc = checkpoint.get('best_val_auc', -1.0)
                best_epoch_metrics = checkpoint.get('best_epoch_metrics', None)
                best_val_predictions = checkpoint.get('best_val_predictions', [])
                
                logger.info(f"Restored model state for Fold {fold+1}. Resuming loop from epoch {start_epoch}.")
            
        else:
            best_val_f1 = -1.0
            best_val_auc = -1.0
            best_epoch_metrics = None
            best_val_predictions = []
            
        fold_train_time = 0
        fold_eval_time = 0
        
        for epoch in range(args.epochs):
            if fold == start_fold and epoch < start_epoch:
                # logger.info(f"Skipping Epoch {epoch+1} (Already completed)")
                continue
            
            start_train = time.time()
            model.train()
            total_loss = 0
            
            model.zero_grad(set_to_none=True)
            
            for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                metrics = batch['metrics'].to(device)
                labels = batch['labels'].to(device).unsqueeze(1)
                
                outputs = model(input_ids, attention_mask, metrics)
                loss = criterion(outputs, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                model.zero_grad(set_to_none=True)
                
                total_loss += loss.item()

                del input_ids, attention_mask, metrics, labels, outputs, loss
            
            torch.cuda.empty_cache()
            
            end_train = time.time()
            fold_train_time += (end_train - start_train)
            
            start_eval = time.time()
            model.eval()
            val_preds_probs = []
            val_labels = []
            val_ids = []
            
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    metrics = batch['metrics'].to(device)
                    labels = batch['labels'].to(device).unsqueeze(1)
                    instance_ids = batch['instance_ids']
                    
                    outputs = model(input_ids, attention_mask, metrics)
                    probs = torch.sigmoid(outputs).cpu().numpy()
                    
                    val_preds_probs.extend(probs.flatten().tolist())
                    val_labels.extend(labels.cpu().numpy().flatten().tolist())
                    val_ids.extend(instance_ids)

                    del input_ids, attention_mask, metrics, labels, outputs

            torch.cuda.empty_cache()
            
            best_threshold = 0.5
            best_thresh_f1 = -1.0
            thresholds = np.arange(0.1, 0.95, 0.05)
            for thresh in thresholds:
                temp_preds = [1 if p > thresh else 0 for p in val_preds_probs]
                temp_f1 = f1_score(val_labels, temp_preds, zero_division=0)
                if temp_f1 > best_thresh_f1:
                    best_thresh_f1 = temp_f1
                    best_threshold = thresh
            
            val_preds_binary = [1 if p > best_threshold else 0 for p in val_preds_probs]
            val_acc = accuracy_score(val_labels, val_preds_binary)
            val_prec = precision_score(val_labels, val_preds_binary, zero_division=0)
            val_f1 = f1_score(val_labels, val_preds_binary, zero_division=0)
            val_rec = recall_score(val_labels, val_preds_binary, zero_division=0)
            val_mcc = matthews_corrcoef(val_labels, val_preds_binary)
            try:
                val_auc = roc_auc_score(val_labels, val_preds_probs)
            except ValueError:
                val_auc = 0.0
                
            val_pr_auc = average_precision_score(val_labels, val_preds_probs)
            
            tn, fp, fn, tp = confusion_matrix(val_labels, val_preds_binary).ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            val_g_mean = np.sqrt(val_rec * specificity)
            
            end_eval = time.time()
            fold_eval_time += (end_eval - start_eval)
                
            logger.info(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}, F1={val_f1:.4f}, Rec={val_rec:.4f}, AUC={val_auc:.4f}, G-Mean={val_g_mean:.4f}")
            
            if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_auc > best_val_auc):
                best_val_f1 = val_f1
                best_val_auc = val_auc
                
                tn, fp, fn, tp = confusion_matrix(val_labels, val_preds_binary).ravel()
                
                best_epoch_metrics = {
                    "fold": fold + 1,
                    "accuracy": val_acc,
                    "precision": val_prec,
                    "recall": val_rec,
                    "f1": val_f1,
                    "mcc": val_mcc,
                    "auc": val_auc,
                    "pr_auc": val_pr_auc,
                    "g_mean": val_g_mean,
                    "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                    "best_threshold": best_threshold,
                    "best_epoch": epoch + 1
                }
                logger.info(f"New best model found!")
                
                best_val_predictions = []
                val_preds_binary_best = [1 if p > best_threshold else 0 for p in val_preds_probs]
                for i in range(len(val_ids)):
                    best_val_predictions.append({
                        "instance_id": val_ids[i],
                        "actual": int(val_labels[i]),
                        "predicted": int(val_preds_binary_best[i]),
                        "probability": float(val_preds_probs[i]),
                        "fold": fold + 1
                    })
            
            checkpoint_state = {
                'fold': fold,
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'fold_results': fold_results, # History of previous folds
                'all_detailed_predictions': all_detailed_predictions, # History including previous folds
                # Current fold partial bests
                'best_val_f1': best_val_f1,
                'best_val_auc': best_val_auc,
                'best_epoch_metrics': best_epoch_metrics,
                'best_val_predictions': best_val_predictions
            }
            torch.save(checkpoint_state, os.path.join(output_dir, "checkpoint_latest.pt"))
            logger.info(f"Saved checkpoint to {os.path.join(output_dir, 'checkpoint_latest.pt')}")

            del checkpoint_state
            gc.collect()
            torch.cuda.empty_cache()

        if best_epoch_metrics is None:
             best_epoch_metrics = {"fold": fold + 1, "f1": 0.0}

        fold_results.append(best_epoch_metrics)
        if best_val_predictions:
            all_detailed_predictions.extend(best_val_predictions)
            
        all_fold_train_times.append(fold_train_time)
        all_fold_eval_times.append(fold_eval_time)
        logger.info(f"Fold {fold+1} Training Time: {fold_train_time:.2f}s, Evaluation Time: {fold_eval_time:.2f}s")
            
        with open(os.path.join(output_dir, "evaluation_results.json"), "w") as f:
            json.dump(fold_results, f, indent=4)
            
        with open(os.path.join(output_dir, "prediction_details.json"), "w") as f:
            json.dump(all_detailed_predictions, f, indent=4)
        logger.info(f"Saved incremental results for Fold {fold+1}")
        
    with open(os.path.join(output_dir, "data_splits.json"), "w") as f:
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
    logger.info(f"Average G-Mean: {avg_g_mean:.4f}")
    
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
    parser.add_argument("--model_name", type=str, default="codellama/CodeLlama-7b-hf", help="HuggingFace model name")
    parser.add_argument("--sample_ratio", type=float, default=1, help="Ratio of data to use")
    parser.add_argument("--n_splits", type=int, default=10, help="Number of CV folds")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size (Lower for Llama)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs per fold")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max_len", type=int, default=512, help="Max sequence length")
    parser.add_argument("--hidden_dim", type=int, default=128, help="Hidden dimension for MLP")
    parser.add_argument("--alpha", type=float, default=0.25, help="Focal Loss alpha")
    parser.add_argument("--auto_alpha", action="store_true", help="Automatically calculate alpha")
    parser.add_argument("--gamma", type=float, default=2.0, help="Focal Loss gamma")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log_file", type=str, default="training_llama.log", help="Path to log file")
    parser.add_argument("--undersample", action="store_true", help="Apply undersampling to training data")
    parser.add_argument("--global_undersample", action="store_true", help="Apply global undersampling")
    parser.add_argument("--loss", type=str, default="focal", choices=["focal", "ce"], help="Loss function")
    parser.add_argument("--input_mode", type=str, default="code", choices=["all", "code", "metrics"], help="Input mode")
    parser.add_argument("--target_satd_type", type=str, default=None, help="Specific SATD classification")
    parser.add_argument("--cv_strategy", type=str, default="kfold", choices=["kfold", "lopo"], help="CV strategy")
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze Llama parameters (train only classifier)")
    parser.add_argument("--use_lora", action="store_true", help="Use LoRA (Low-Rank Adaptation) for efficient fine-tuning")
    parser.add_argument("--resume_dir", type=str, default=None, help="Directory to resume training from (must contain checkpoint_latest.pt)")
    
    args = parser.parse_args()
    train(args)
