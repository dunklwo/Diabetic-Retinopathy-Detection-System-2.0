"""
GradCAM for Vision Transformer (ViT) — hooks last transformer block.
"""
import numpy as np
import cv2
import torch
import torch.nn as nn


class ViTGradCAM:
    def __init__(self, model):
        self.model = model
        self._activations = None
        self._gradients   = None
        last_block = model.vit.blocks[-1]
        self._fwd = last_block.register_forward_hook(self._save_act)
        self._bwd = last_block.register_full_backward_hook(self._save_grad)

    def _save_act(self, m, inp, out):
        self._activations = out.detach()

    def _save_grad(self, m, gin, gout):
        self._gradients = gout[0].detach()

    def remove_hooks(self):
        self._fwd.remove()
        self._bwd.remove()

    def generate(self, input_tensor, target_image_np):
        """
        Args:
            input_tensor    : (1,3,384,384) preprocessed tensor
            target_image_np : (384,384,3) uint8 RGB — image to overlay on
        Returns:
            overlay: (384,384,3) uint8 RGB heatmap overlay
        """
        device = next(self.model.parameters()).device
        x = input_tensor.to(device).requires_grad_(True)

        self.model.eval()
        self.model.zero_grad()
        score = self.model(x)
        score.backward()

        num_patches = self.model.vit.patch_embed.num_patches
        patch_act  = self._activations[0, -num_patches:, :]
        patch_grad = self._gradients[0,  -num_patches:, :]

        weights = patch_grad.mean(dim=-1)
        cam = torch.relu((weights.unsqueeze(-1) * patch_act).sum(dim=-1))

        gs = int(num_patches ** 0.5)
        cam_2d = cam.reshape(gs, gs).cpu().numpy()
        if cam_2d.max() > 0:
            cam_2d = cam_2d / cam_2d.max()

        H, W = target_image_np.shape[:2]
        cam_up = cv2.resize(cam_2d, (W, H), interpolation=cv2.INTER_CUBIC)
        cam_up = np.clip(cam_up, 0, 1)

        heatmap     = cv2.applyColorMap((cam_up * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay     = cv2.addWeighted(target_image_np, 0.55, heatmap_rgb, 0.45, 0)
        return overlay.astype(np.uint8)
