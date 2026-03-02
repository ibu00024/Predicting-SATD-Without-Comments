import re
import numpy as np
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer

import re
from collections import defaultdict

NUMERICAL_KEYS = [
    'loc', 'statementNbr', 'cyclomaticComplexity', 'declarationNbr', 
    'expressionNbr', 'identifierNbr', 'methodcallNbr', 'parameterNbr', 
    'commentNbr', 'readability'
]

def remove_satd_comments(source_code, satd_list):
    if not satd_list:
        return source_code, False
        
    cleaned_code = source_code
    found_any = False
    
    for item in satd_list:
        comment_text = item.get('comment', '')
        if not comment_text:
            continue

        escaped_text = re.escape(comment_text)
        
        pattern_single = r'//\s*' + escaped_text
        
        pattern_multi = r'/\*\s*' + escaped_text + r'\s*\*/'
        
        if re.search(pattern_single, cleaned_code):
            cleaned_code, count = re.subn(r'^\s*//\s*' + escaped_text + r'\s*$', '', cleaned_code, flags=re.MULTILINE)
            if count == 0:
                cleaned_code, count = re.subn(pattern_single, '', cleaned_code)
            
            if count > 0:
                found_any = True
                
        elif re.search(pattern_multi, cleaned_code, flags=re.DOTALL):
             cleaned_code, count = re.subn(pattern_multi, '', cleaned_code, flags=re.DOTALL)
             if count > 0:
                 found_any = True
                 
        elif comment_text in cleaned_code:
            cleaned_code = cleaned_code.replace(comment_text, "")
            found_any = True
            
    return cleaned_code, found_any

def normalize_project_metrics(methods):
    grouped_methods = defaultdict(list)
    for method in methods:
        origin = method.get('origin_file', 'unknown')
        grouped_methods[origin].append(method)
        
    print(f"Normalizing metrics for {len(grouped_methods)} projects/files...")
    
    for origin, group in grouped_methods.items():
        if not group:
            continue
            
        data_matrix = []
        for method in group:
            row = [float(method.get(key, 0)) for key in NUMERICAL_KEYS]
            data_matrix.append(row)
        
        data_matrix = np.array(data_matrix)
        
        scaler = StandardScaler()
        scaled_matrix = scaler.fit_transform(data_matrix)
        scaled_matrix = np.nan_to_num(scaled_matrix, nan=0.0, posinf=0.0, neginf=0.0)
        
        for i, method in enumerate(group):
            for j, key in enumerate(NUMERICAL_KEYS):
                method[key] = scaled_matrix[i, j]
                
    print("Per-project normalization complete.")

def preprocess_methods(methods, target_classification=None):
    """
    Preprocesses a list of method objects:
    1. Removes SATD comments from source code (ONLY SATD comments).
    2. Extracts and normalizes numerical metrics.
    3. Multi-hot encodes list metrics (checkStyle, PMD).
    
    Returns:
        processed_data: List of dicts with 'source_code', 'metrics_vector', 'label'
        scaler: Fitted StandardScaler
        mlb_checkstyle: Fitted MultiLabelBinarizer for CheckStyle
        mlb_pmd: Fitted MultiLabelBinarizer for PMD
    """
    
    processed_data = []
    
    raw_numerical_metrics = []
    raw_checkstyle = []
    raw_pmd = []
    
    numerical_keys = NUMERICAL_KEYS
    
    for method in methods:
        satd_list = method.get('satdClassification', [])
        
        if target_classification and satd_list:
            satd_list = [item for item in satd_list if item.get('classification') == target_classification]
            
        is_satd = 1 if satd_list and len(satd_list) > 0 else 0
        
        source_code = method.get('sourceCode', "")
        
        if is_satd:
            source_code, found_satd = remove_satd_comments(source_code, satd_list)
            
            if not found_satd:
                is_satd = 0
        
        metrics_values = [method.get(key, 0) for key in numerical_keys]
        raw_numerical_metrics.append(metrics_values)
        
        cs = method.get('checkStyle', [])
        cs = [tag for tag in cs if tag != 'TodoCommentCheck']
        raw_checkstyle.append(cs)
        
        pmd = method.get('PMD', [])
        raw_pmd.append(pmd)
        
        processed_data.append({
            'source_code': source_code,
            'label': is_satd,
            'origin_file': method.get('origin_file', 'unknown'),
            'instance_id': method.get('instance_id', 'unknown')
        })
        
    mlb_checkstyle = MultiLabelBinarizer()
    encoded_checkstyle = mlb_checkstyle.fit_transform(raw_checkstyle)
    
    mlb_pmd = MultiLabelBinarizer()
    encoded_pmd = mlb_pmd.fit_transform(raw_pmd)
    
    combined_categorical = np.hstack((encoded_checkstyle, encoded_pmd))
    
    for i, data in enumerate(processed_data):
        data['raw_numerical'] = raw_numerical_metrics[i]
        data['categorical_vector'] = combined_categorical[i]
        
    feature_names = numerical_keys + list(mlb_checkstyle.classes_) + list(mlb_pmd.classes_)
        
    return processed_data, mlb_checkstyle, mlb_pmd, feature_names

def get_metrics_dim(processed_data):
    if not processed_data:
        return 0
    num_dim = len(processed_data[0]['raw_numerical'])
    cat_dim = len(processed_data[0]['categorical_vector'])
    return num_dim + cat_dim
