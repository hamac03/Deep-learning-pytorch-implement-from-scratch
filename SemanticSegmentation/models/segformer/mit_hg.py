import torch
import torch.nn as nn
from transformers import SegformerModel, SegformerConfig
import transformers
transformers.utils.logging.set_verbosity_error()
class MiTBackbone(nn.Module):
    def __init__(self, model_name: str = "nvidia/mit-b0"):
        super().__init__()
        
        self.model = SegformerModel.from_pretrained(model_name)
        if "mit-b0" in model_name:
            self.channels = [32, 64, 160, 256]
        else:
            self.channels = [64, 128, 320, 512]
    def forward(self, pixel_values: torch.Tensor):
        outputs = self.model(pixel_values, output_hidden_states=True)
        # Stage 1 (H/4, W/4)
        # Stage 2 (H/8, W/8)
        # Stage 3 (H/16, W/16)
        # Stage 4 (H/32, W/32)
        all_hidden_states = outputs.hidden_states
        
        return all_hidden_states


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Initialize backbone
    backbone = MiTBackbone("nvidia/mit-b0").to(device)
    backbone.train()  # Set to training mode
    
    # Dummy input: Batch size 2, 3 channels, 512x512 resolution
    dummy_input = torch.randn(2, 3, 512, 512).to(device)
    
    # Forward pass
    features = backbone(dummy_input)
    
    print(f"Number of stages extracted: {len(features)}")
    for i, f in enumerate(features):
        print(f"Stage {i+1} Feature Shape: {f.shape} | Requires Grad: {f.requires_grad}")