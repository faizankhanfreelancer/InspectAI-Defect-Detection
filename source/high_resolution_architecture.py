import torch
import torch.nn as nn
import torch.nn.functional as F

class HighResolutionDPGS(nn.Module):

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.backbone.requires_grad_(False)
        self.detail_branch = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.SiLU(), nn.Conv2d(16, 16, 3, padding=1, groups=16), nn.Conv2d(16, 24, 1), nn.GroupNorm(4, 24), nn.SiLU(), nn.Conv2d(24, 24, 3, padding=2, dilation=2, groups=24), nn.Conv2d(24, 16, 1), nn.GroupNorm(4, 16), nn.SiLU())
        self.fusion = nn.Sequential(nn.Conv2d(20, 16, 1), nn.GroupNorm(4, 16), nn.SiLU(), nn.Conv2d(16, 4, 1))
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, x):
        with torch.no_grad():
            semantic_logits = self.backbone.base(x)
        details = self.detail_branch(x)
        combined = torch.cat([details, semantic_logits], dim=1)
        correction = self.fusion(combined)
        fused_logits = semantic_logits + correction
        rgb = (x * self.backbone.std + self.backbone.mean).clamp(0, 1)
        glare_correction = self.backbone.gate(rgb, fused_logits)
        return fused_logits - glare_correction

def corrected_hr_forward(self, x):
    self.backbone.eval()
    with torch.no_grad():
        semantic_logits = self.backbone(x)
    details = self.detail_branch(x)
    combined = torch.cat([details, semantic_logits], dim=1)
    correction = self.fusion(combined)
    return semantic_logits + correction

HighResolutionDPGS.forward = corrected_hr_forward
