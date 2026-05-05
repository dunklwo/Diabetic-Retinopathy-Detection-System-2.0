"""
GreenRegressor — RETFound-Green ViT backbone with regression head.
Architecture:
  • Backbone : vit_small_patch14_reg4_dinov2 (timm) @ 384×384
  • Head     : Linear(384,128) → ReLU → Dropout(0.3) → Linear(128,1) → Sigmoid × 4
  • Output   : continuous score in [0, 4]
"""
import torch
import torch.nn as nn
import timm


class GreenRegressor(nn.Module):
    EMBED_DIM = 384

    def __init__(self, checkpoint_path=None):
        super().__init__()
        self.vit = timm.create_model(
            "vit_small_patch14_reg4_dinov2",
            img_size=384,
            num_classes=0,
            pretrained=False,
        )
        self.head = nn.Sequential(
            nn.Linear(self.EMBED_DIM, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )
        if checkpoint_path is not None:
            self._load_checkpoint(checkpoint_path)

    def forward(self, x):
        return self.head(self.vit(x)).squeeze(-1) * 4.0

    def _load_checkpoint(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        missing, unexpected = self.load_state_dict(state, strict=False)
        if missing:
            print(f"[model] Missing  : {missing[:3]}")
        if unexpected:
            print(f"[model] Unexpected: {unexpected[:3]}")
        print(f"[model] Loaded from {path}")

    @staticmethod
    def score_to_grade(score):
        return int(min(max(round(float(score)), 0), 4))

    @staticmethod
    def grade_label(grade):
        return {0:"No DR", 1:"Mild DR", 2:"Moderate DR",
                3:"Severe DR", 4:"Proliferative DR"}.get(grade, "Unknown")
