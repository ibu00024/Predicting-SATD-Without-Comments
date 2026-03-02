import json
import os
import glob
import random
from sklearn.model_selection import StratifiedShuffleSplit

def load_dataset(dataset_dir):
    """
    Loads all JSON files from the dataset directory.
    Assumes each file contains a list of method objects.
    Adds 'origin_file' to each method object to track its source project.
    """
    all_methods = []
    json_files = sorted(glob.glob(os.path.join(dataset_dir, "*_method.json")))
    
    print(f"Found {len(json_files)} JSON files.")
    
    for file_path in json_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    # Inject origin_file for per-project normalization
                    filename = os.path.basename(file_path)
                    for i, item in enumerate(data):
                        item['origin_file'] = filename
                        item['instance_id'] = f"{filename}#{i}"
                    all_methods.extend(data)
                else:
                    print(f"Warning: {file_path} does not contain a list. Skipping.")
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            
    print(f"Total methods loaded: {len(all_methods)}")
    return all_methods

def get_labels(methods, target_classification=None):
    """
    Extracts labels from methods.
    SATD if len(satdClassification) > 0, else Non-SATD.
    If target_classification is provided, only considers SATD of that specific type.
    """
    labels = []
    for method in methods:
        is_satd = False
        satd_list = method.get('satdClassification', [])
        
        if satd_list and len(satd_list) > 0:
            if target_classification:
                for item in satd_list:
                    if item.get('classification') == target_classification:
                        is_satd = True
                        break
            else:
                is_satd = True
        
        labels.append(1 if is_satd else 0)
    return labels

def stratified_sample(methods, sample_ratio, random_state=42, target_classification=None):
    """
    Performs stratified sampling on the dataset.
    """
    if sample_ratio >= 1.0:
        return methods

    labels = get_labels(methods, target_classification=target_classification)
    
    sss = StratifiedShuffleSplit(n_splits=1, train_size=sample_ratio, random_state=random_state)
    
    dummy_X = range(len(methods))
    
    for train_index, _ in sss.split(dummy_X, labels):
        sampled_methods = [methods[i] for i in train_index]
        return sampled_methods
    
    return methods

def undersample(methods, random_state=42, target_classification=None):
    """
    Undersamples the majority class (Non-SATD) to match the minority class (SATD).
    Returns a balanced list of methods.
    """
    labels = get_labels(methods, target_classification=target_classification)
    
    satd_methods = [m for m, l in zip(methods, labels) if l == 1]
    non_satd_methods = [m for m, l in zip(methods, labels) if l == 0]
    
    n_satd = len(satd_methods)
    n_non_satd = len(non_satd_methods)
    
    if n_satd == 0 or n_non_satd == 0:
        return methods
        
    if n_satd > n_non_satd:
        random.seed(random_state)
        satd_methods = random.sample(satd_methods, n_non_satd)
    elif n_non_satd > n_satd:
        random.seed(random_state)
        non_satd_methods = random.sample(non_satd_methods, n_satd)
        
    balanced_methods = satd_methods + non_satd_methods
    random.seed(random_state)
    random.shuffle(balanced_methods)
    
    return balanced_methods
