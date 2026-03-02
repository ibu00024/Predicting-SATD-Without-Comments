import torch
import torch.nn as nn
from transformers import AutoModel
from peft import get_peft_model, LoraConfig, TaskType

class SATDLlamaModel(nn.Module):
    def __init__(self, metrics_dim, model_name="codellama/CodeLlama-7b-hf", hidden_dim=256, dropout=0.3, input_mode='all', use_lora=False, freeze_backbone=False):
        super(SATDLlamaModel, self).__init__()
        self.input_mode = input_mode
        self.use_lora = use_lora
        
        if self.input_mode in ['all', 'code']:
            self.llama = AutoModel.from_pretrained(model_name)
            
            if use_lora:
                peft_config = LoraConfig(
                    task_type=TaskType.FEATURE_EXTRACTION, 
                    inference_mode=False, 
                    r=8, 
                    lora_alpha=32, 
                    lora_dropout=0.1,
                    target_modules=["q_proj", "v_proj"] 
                )
                self.llama = get_peft_model(self.llama, peft_config)
                print("LoRA Adapter applied.")
                self.llama.print_trainable_parameters()
                
            elif freeze_backbone:
                for param in self.llama.parameters():
                    param.requires_grad = False

            self.hidden_size = self.llama.config.hidden_size
        else:
            self.llama = None
            self.hidden_size = 0
            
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
        
        if self.input_mode == 'all':
            classifier_input_dim = self.hidden_size + hidden_dim
        elif self.input_mode == 'code':
            classifier_input_dim = self.hidden_size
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
        
        if self.input_mode in ['all', 'code']:
            outputs = self.llama(input_ids=input_ids, attention_mask=attention_mask)
            hidden_states = outputs.last_hidden_state # [batch_size, seq_len, hidden_size]

            input_mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            pooled_output = sum_embeddings / sum_mask # [batch_size, hidden_size]
            
            features.append(pooled_output)
        
        if self.input_mode in ['all', 'metrics']:
            metrics_output = self.metrics_mlp(metrics) # [batch_size, hidden_dim]
            features.append(metrics_output)
        
        if len(features) > 1:
            combined = torch.cat(features, dim=1)
        else:
            combined = features[0]
        
        logits = self.classifier(combined)
        logits = torch.clamp(logits, min=-50, max=50)
        return logits
