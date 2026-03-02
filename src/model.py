import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from torch.utils.data import Dataset

class SATDDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        source_code = item['source_code']
        metrics = item['metrics_vector']
        label = item['label']

        encoding = self.tokenizer(
            source_code,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'metrics': torch.tensor(metrics, dtype=torch.float),
            'labels': torch.tensor(label, dtype=torch.float),
            'instance_ids': item.get('instance_id', 'unknown')
        }

class SATDModel(nn.Module):
    def __init__(self, metrics_dim, hidden_dim=256, dropout=0.3, input_mode='all'):
        super(SATDModel, self).__init__()
        self.input_mode = input_mode
        
        # Initialize CodeBERT if needed
        if self.input_mode in ['all', 'code']:
            self.codebert = AutoModel.from_pretrained("microsoft/codebert-base")
        else:
            self.codebert = None
            
        # Initialize Metrics MLP if needed
        if self.input_mode in ['all', 'metrics']:
            self.metrics_mlp = nn.Sequential(
                nn.Linear(metrics_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU()
            )
        else:
            self.metrics_mlp = None
        
        # Determine classifier input dimension
        if self.input_mode == 'all':
            classifier_input_dim = 768 + hidden_dim
        elif self.input_mode == 'code':
            classifier_input_dim = 768
        elif self.input_mode == 'metrics':
            classifier_input_dim = hidden_dim
        else:
            raise ValueError(f"Invalid input_mode: {input_mode}")
            
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, input_ids, attention_mask, metrics):
        features = []
        
        # CodeBERT output
        if self.input_mode in ['all', 'code']:
            outputs = self.codebert(input_ids=input_ids, attention_mask=attention_mask)
            pooled_output = outputs.pooler_output  # [batch_size, 768]
            features.append(pooled_output)
        
        # Metrics MLP output
        if self.input_mode in ['all', 'metrics']:
            metrics_output = self.metrics_mlp(metrics) # [batch_size, hidden_dim]
            features.append(metrics_output)
        
        # Concatenate features if multiple
        if len(features) > 1:
            combined = torch.cat(features, dim=1)
        else:
            combined = features[0]
        
        logits = self.classifier(combined)
        logits = torch.clamp(logits, min=-50, max=50)
        return logits

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = nn.BCEWithLogitsLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-bce_loss)
        
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        focal_loss = alpha_t * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
