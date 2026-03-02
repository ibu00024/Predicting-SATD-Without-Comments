import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.cluster import hierarchy

def remove_useless_features(X, variance_threshold=0.99):
    
    n_samples = X.shape[0]
    keep_indices = []
    
    for i in range(X.shape[1]):
        col = X[:, i]
        unique, counts = np.unique(col, return_counts=True)
        
        if len(unique) <= 1:
            continue
            
        max_freq = np.max(counts) / n_samples
        
        # If one value dominates > threshold (e.g. 99%), skip
        if max_freq > variance_threshold:
            continue
            
        keep_indices.append(i)
        
    return np.array(keep_indices)

def remove_correlated_features(X, threshold=0.8):
    if X.shape[1] < 2:
        return np.arange(X.shape[1])
        
    corr_matrix, _ = spearmanr(X, axis=0)
    
    corr_matrix = np.nan_to_num(corr_matrix)
    
    dist_matrix = 1 - np.abs(corr_matrix)
    
    np.fill_diagonal(dist_matrix, 0)
    
    from scipy.spatial.distance import squareform
    condensed_dist = squareform(dist_matrix, checks=False)
    
    linkage_matrix = hierarchy.linkage(condensed_dist, method='average')
    
    dist_threshold = 1.0 - threshold
    cluster_labels = hierarchy.fcluster(linkage_matrix, t=dist_threshold, criterion='distance')
    
    selected_indices = []
    unique_clusters = np.unique(cluster_labels)
    
    for cluster_id in unique_clusters:
        indices_in_cluster = np.where(cluster_labels == cluster_id)[0]
        
        selected_indices.append(indices_in_cluster[0])
        
    return np.array(selected_indices)

def select_features(X, y, variance_threshold=0.99, correlation_threshold=0.8):
    # 1. Remove Useless Features
    keep_idx_var = remove_useless_features(X, variance_threshold)
    X_filtered = X[:, keep_idx_var]
    
    # 2. Remove Correlated Features
    if X_filtered.shape[1] > 0:
        corr_matrix, _ = spearmanr(X_filtered, axis=0)
        corr_matrix = np.nan_to_num(corr_matrix)
        
        dist_matrix = 1 - np.abs(corr_matrix)
        np.fill_diagonal(dist_matrix, 0)
        
        from scipy.spatial.distance import squareform
        condensed_dist = squareform(dist_matrix, checks=False)
        linkage_matrix = hierarchy.linkage(condensed_dist, method='average')
        
        dist_threshold = 1.0 - correlation_threshold
        cluster_labels = hierarchy.fcluster(linkage_matrix, t=dist_threshold, criterion='distance')
        
        final_selected_indices_local = []
        unique_clusters = np.unique(cluster_labels)
        
        corrs_with_y = []
        for i in range(X_filtered.shape[1]):
            corr, _ = spearmanr(X_filtered[:, i], y)
            corrs_with_y.append(abs(corr))
            
        for cluster_id in unique_clusters:
            indices_in_cluster = np.where(cluster_labels == cluster_id)[0]
            
            best_idx_in_cluster = indices_in_cluster[np.argmax([corrs_with_y[i] for i in indices_in_cluster])]
            final_selected_indices_local.append(best_idx_in_cluster)
            
        final_selected_indices = keep_idx_var[final_selected_indices_local]
        return np.sort(final_selected_indices)
        
    return np.array([])
