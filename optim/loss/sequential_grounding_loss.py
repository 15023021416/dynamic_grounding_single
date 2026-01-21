from einops import rearrange
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from optim.loss.loss import LOSS_REGISTRY
from optim.loss.query3d_loss import cross_entropy

@LOSS_REGISTRY.register()
class LLMLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        
    def forward(self, data_dict):
        llm_logits = data_dict['llm_logits']
        llm_labels = data_dict['llm_labels']
        num_tokens_for_loss = data_dict['num_tokens_for_loss']
        bs = data_dict['bs']
        loss = F.cross_entropy(llm_logits, llm_labels, reduction='none')
        loss = rearrange(loss, '(b t) -> b t', b=bs)
        loss = loss.sum(1) / num_tokens_for_loss   # (B,)
        loss = loss.mean()
        return loss

@LOSS_REGISTRY.register()
class SequentialGroundLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        
    def forward(self, data_dict):
        ground_logits = data_dict['ground_logits']
        ground_label = data_dict['ground_label']
        logits = ground_logits.view(-1, ground_logits.shape[-1])
        label = ground_label.view(-1)
        loss = F.cross_entropy(logits, label)
        return loss

@LOSS_REGISTRY.register()
class AnchorLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()

    def forward(self, data_dict):
        if 'anchor_logits' not in data_dict or 'anchor_label' not in data_dict:
            return torch.tensor(0.0, device=data_dict['llm_logits'].device, requires_grad=True)
            
        anchor_logits = data_dict['anchor_logits']
        anchor_label = data_dict['anchor_label']
        
        # anchor_logits: (B, N)
        # anchor_label: (B,) or (B, K)
        
        # Check if we have valid labels (not -1)
        # If anchor_label is a list or tensor of shape (B, ...), we need to flatten
        
        logits = anchor_logits
        label = anchor_label
        
        if label.dim() > 1:
            # If multiple anchors per sample, we might need a different loss or just take the first valid one
            # For simplicity and minimal change, let's assume single label or handle multi-label if needed
            # But CrossEntropy expects class indices.
            # If label has multiple valid indices, this is tricky with standard CE.
            # Let's assume for now we flatten if it matches batch size
            label = label.view(-1)
            
        # Filter out -1 labels
        valid_mask = (label != -1)
        if not valid_mask.any():
             return torch.tensor(0.0, device=logits.device, requires_grad=True)
             
        loss = F.cross_entropy(logits[valid_mask], label[valid_mask])
        return loss

        