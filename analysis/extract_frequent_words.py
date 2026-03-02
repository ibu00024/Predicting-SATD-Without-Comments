import json
import os
import glob
import re
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

def load_unique_predictions(filepath):
    """Loads unique predictions from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)

def load_dataset_map(dataset_dir):
    """
    Builds a map from instance_id to source_code and comment content.
    Returns: {instance_id: {'source': source_code, 'comments': [comment_texts]}}
    """
    data_map = {}
    json_files = glob.glob(os.path.join(dataset_dir, '*.json'))
    
    print(f"Loading dataset from {dataset_dir}...")
    for filepath in json_files:
        filename = os.path.basename(filepath)
        with open(filepath, 'r') as f:
            data = json.load(f)
            
        for idx, item in enumerate(data):
            instance_id = f"{filename}#{idx}"
            
            source_code = item.get('sourceCode', '')
            
            comments = []
            if 'satdClassification' in item:
                for classification_obj in item['satdClassification']:
                    if 'comment' in classification_obj:
                        comments.append(classification_obj['comment'])
            
            data_map[instance_id] = {
                'source': source_code,
                'comments': comments
            }
            
    return data_map

def extract_top_words(texts, top_n=20, name=""):
    """
    Extracts top N frequent words from a list of texts using CountVectorizer.
    """
    if not texts:
        print(f"[{name}] No texts to analyze.")
        return []
        
    import nltk
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
        
    from nltk.corpus import stopwords
    nltk_stop_words = stopwords.words('english')
    
    try:
        vectorizer = CountVectorizer(stop_words=nltk_stop_words, max_features=top_n, token_pattern=r'(?u)\b[a-zA-Z]{3,}\b')
        X = vectorizer.fit_transform(texts)
        
        words = vectorizer.get_feature_names_out()
        counts = X.sum(axis=0).A1
        
        word_counts = list(zip(words, counts))
        word_counts.sort(key=lambda x: x[1], reverse=True)
        
        return word_counts
    except ValueError as e:
        print(f"[{name}] Error in vectorization (likely empty vocabulary): {e}")
        return []

def main():
    unique_preds_path = 'results/metric_analysis/unique_correct_predictions.json'
    dataset_dir = 'dataset'
    output_dir = 'results/metric_analysis'
    os.makedirs(output_dir, exist_ok=True)
    
    unique_preds = load_unique_predictions(unique_preds_path)
    data_map = load_dataset_map(dataset_dir)
    
    models = ['codebert_only', 'rf_only']
    model_labels = {'codebert_only': 'SILENT (CodeBERT)', 'rf_only': 'Random Forest'}
    
    output_lines = []
    
    for model_key in models:
        model_name = model_labels.get(model_key, model_key)
        instance_ids = unique_preds.get(model_key, [])
        
        print(f"\nProcessing {model_name} ({len(instance_ids)} instances)...")
        output_lines.append(f"--- {model_name} ({len(instance_ids)} instances) ---")
        
        source_codes = []
        satd_comments = []
        
        for instance_id in instance_ids:
            if instance_id in data_map:
                item = data_map[instance_id]
                if item['source']:
                    source_codes.append(item['source'])
                if item['comments']:
                    satd_comments.extend(item['comments'])
            else:
                print(f"Warning: Instance {instance_id} not found in dataset map.")
        
        top_source = extract_top_words(source_codes, top_n=20, name=f"{model_name} Source")
        
        output_lines.append("\nTop 20 Frequent Words in Source Code:")
        for word, count in top_source:
             output_lines.append(f"  {word}: {count}")
            
        top_comments = extract_top_words(satd_comments, top_n=20, name=f"{model_name} Comments")
        
        output_lines.append("\nTop 20 Frequent Words in SATD Comments:")
        for word, count in top_comments:
            output_lines.append(f"  {word}: {count}")
            
        output_lines.append("\n" + "="*40 + "\n")

    output_file = os.path.join(output_dir, 'frequent_words.txt')
    with open(output_file, 'w') as f:
        f.write('\n'.join(output_lines))
        
    print(f"\nAnalysis complete. Results saved to {output_file}")

if __name__ == "__main__":
    main()
