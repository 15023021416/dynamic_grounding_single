
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from modules.build import HEADS_REGISTRY
from model.sequential_grounder import SequentialGrounder
from modules.heads.grounding_head import AnchorHead
from accelerate import Accelerator
Accelerator()

# Mock Config
cfg = OmegaConf.create({
    "model": {
        "llm": {
            "name": "vicuna",
            "cfg_path": "dummy_path",
            "truncation_side": "right",
            "max_context_len": 256,
            "max_out_len": 256,
            "lora": {"flag": False}
        },
        "vision2d": {
            "name": "GridFeatureExtractor2D",
            "backbone_name": "resnet50", # Dummy
            "backbone_pretrain_dataset": "imagenet",
            "use_pretrain": False,
            "pooling": "avg",
            "freeze": True
        },
        "vision3d": {
            "name": "OSE3D",
            "hidden_dim": 256,
            "use_spatial_attn": True
        },
        "clip_txt_guidance": {"flag": False},
        "ground_head": {
            "name": "GroundHeadV1",
            "args": {"hidden_size": 384, "input_size": 768, "sem_cls_size": 607}
        },
        "heads": {
            "head_list": ["ground_head", "anchor_head"],
            "anchor_head": {
                "name": "AnchorHead",
                "args": {"input_size": 768, "hidden_size": 768, "dropout": 0.3}
            },
            "ground_head": {
                "name": "GroundHeadV1",
                "args": {"hidden_size": 384, "input_size": 768, "sem_cls_size": 607}
            }
        }
    },
    "solver": {"lr": 1e-4},
    "eval": {"predict_mode": False}
})

# Mock Helpers
class MockModule(nn.Module):
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()
    
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.out_channels = 768
        self.config = OmegaConf.create({"hidden_size": 768})
        
    def add_special_tokens(self, *args, **kwargs): return 0
    def resize_token_embeddings(self, *args, **kwargs): pass
    def eval(self): pass
    def __len__(self): return 100
    def forward(self, x, *args, **kwargs):
        if isinstance(x, dict): return x
        if hasattr(x, 'shape'):
             # Simulate AnchorHead return
             if len(args) > 0: # If masks provided, assume AnchorHead call
                 B, N, _ = x.shape
                 return torch.randn(B, N), torch.randint(0, N, (B, 3)), torch.randn(B, 3)
             return torch.randn(x.shape[0], 768)
        return torch.randn(2, 768) # Fallback
    def resize_token_embeddings(self, x): pass
    def get_input_embeddings(self):
        return nn.Embedding(100, 768)

def mock_build(cfg):
    return MockModule()

import modules.build
modules.build.build_module_by_name = mock_build
import model.sequential_grounder
model.sequential_grounder.build_module_by_name = mock_build
model.sequential_grounder.LlamaTokenizer = MockModule # Mock tokenizer
model.sequential_grounder.LlamaForCausalLM = MockModule
model.sequential_grounder.AutoTokenizer = MockModule
model.sequential_grounder.AutoModelForCausalLM = MockModule

# Instantiate
model = SequentialGrounder(cfg)

# Mock Data
B = 2
N = 10
D = 768
data_dict = {
    'prompt_before_obj': ['promt'] * B,
    'prompt_middle_1': ['mid1'] * B,
    'prompt_middle_2': ['mid2'] * B,
    'prompt_after_obj': ['instr'] * B,
    'output_gt': ['out'] * B,
    'obj_tokens': torch.randn(B, N, 256), # Raw from pcd_encoder
    'obj_masks': torch.ones(B, N),
    'img_fts': torch.randn(B, 3, 224, 224),
    'img_masks': torch.ones(B, 1),
}

# Run inject
# We need to manually trigger pcd_proj as it's done in forward
model.pcd_proj = nn.Linear(256, 768)
data_dict['obj_tokens'] = model.pcd_proj(data_dict['obj_tokens'])
data_dict['img_tokens'] = torch.randn(B, 49, 768)

# Test _inject_anchor_features
data_dict = model._inject_anchor_features(data_dict)

print("Anchor Logits Shape:", data_dict['anchor_logits'].shape)
print("Anchor TopK Indices Shape:", data_dict['anchor_topk_indices'].shape)
print("Anchor Tokens Shape:", data_dict['anchor_tokens'].shape)
print("Anchor Masks Shape:", data_dict['anchor_masks'].shape)

# Test build_right_justified_sequence
# Mock tokenizer calls
class MockTokenizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.padding_side = 'left'
        self.truncation_side = 'left'
        self.eos_token = '</s>'
        self.bos_token = '<s>'

    def __call__(self, text, **kwargs):
        class Out:
            input_ids = torch.randint(0, 100, (2, 5))
            attention_mask = torch.ones(2, 5)
            def to(self, device): return self
        return Out()
    def convert_tokens_to_ids(self, tokens): return [1]
    
model.llm_tokenizer = MockTokenizer()
model.llm_model.get_input_embeddings = lambda: nn.Embedding(100, 768)

inputs_embeds, attention_mask, lengths = model.build_right_justified_sequence(data_dict)

print("Inputs Embeds Shape:", inputs_embeds.shape)
print("Attention Mask Shape:", attention_mask.shape)
