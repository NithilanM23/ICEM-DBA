import numbers
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .mamba_layer import ICEM_DBAMambaLayer

# =========================================================================
# Restormer / SEM-Net LayerNorm Utilities
# =========================================================================

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type='WithBias'):
        super().__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


# =========================================================================
# Mask-Adaptive Dynamic Local Convolution (MADLC)
# =========================================================================

class MADLC(nn.Module):
    """
    Mask-Adaptive Dynamic Local Convolution (MADLC) branch for fine-grained
    local texture and boundary detail reconstruction inside SEFN:
      1. Mask-aware feature cleaning (prevents corrupted hole domination)
      2. Mask-conditioned dynamic kernel / scale predictor
      3. Multi-scale separable dynamic conv paths (3x3, 5x5, 7x7)
      4. Per-pixel adaptive scale fusion & spatially varying modulation
      5. Feature refinement gating
      6. Zero-initialized residual integration for safe V2 warm-starting
    """
    def __init__(self, dim, reduction=4):
        super().__init__()
        self.dim = dim
        mid_dim = max(16, dim // reduction)

        # Mask-conditioned dynamic kernel & scale attention predictor
        self.kernel_pred = nn.Sequential(
            nn.Conv2d(dim + 1, mid_dim, kernel_size=3, stride=1, padding=1, bias=True),
            nn.GELU()
        )
        self.scale_logits = nn.Conv2d(mid_dim, 3, kernel_size=1, bias=True)
        self.dyn_mod_head = nn.Sequential(
            nn.Conv2d(mid_dim, dim, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

        # Parallel multi-scale local paths (depthwise separable for low VRAM)
        self.path_3x3 = self._make_local_path(dim, kernel_size=3)
        self.path_5x5 = self._make_local_path(dim, kernel_size=5)
        self.path_7x7 = self._make_local_path(dim, kernel_size=7)

        # Feature refinement gating
        self.refine_gate = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

        # Zero-initialized residual scale preserves pretrained V2 behavior at step 0
        self.madlc_alpha = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _make_local_path(dim, kernel_size):
        pad = kernel_size // 2
        if kernel_size == 3:
            return nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=3, padding=pad, groups=dim, bias=False),
                nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            )
        return nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=(1, kernel_size), padding=(0, pad), groups=dim, bias=False),
            nn.Conv2d(dim, dim, kernel_size=(kernel_size, 1), padding=(pad, 0), groups=dim, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
        )

    def forward(self, spatial, mask=None):
        B, C, H, W = spatial.shape
        if mask is None:
            mask_map = torch.zeros(B, 1, H, W, device=spatial.device, dtype=spatial.dtype)
        else:
            mask_map = mask[:, :1, :, :].to(device=spatial.device, dtype=spatial.dtype)
            if mask_map.shape[-2:] != (H, W):
                mask_map = F.interpolate(mask_map, size=(H, W), mode='nearest')

        # 1. Softly attenuate corrupted hole activations while preserving valid boundary context
        feat_clean = spatial * (1.0 - 0.5 * mask_map)

        # 2. Mask-conditioned scale attention weights & per-pixel spatial modulation
        pred_ctx = self.kernel_pred(torch.cat([spatial, mask_map], dim=1))
        scale_weights = F.softmax(self.scale_logits(pred_ctx), dim=1)  # [B, 3, H, W]
        dyn_mod = self.dyn_mod_head(pred_ctx)                            # [B, C, H, W]

        # 3. Three parallel multi-scale local paths
        p3 = self.path_3x3(feat_clean)
        p5 = self.path_5x5(feat_clean)
        p7 = self.path_7x7(feat_clean)

        # 4. Adaptive multi-scale fusion + dynamic modulation
        fused = (
            scale_weights[:, 0:1] * p3
            + scale_weights[:, 1:2] * p5
            + scale_weights[:, 2:3] * p7
        ) * dyn_mod

        # 5. Gated feature refinement + 6. Zero-initialized residual integration
        refined = self.proj_out(fused * self.refine_gate(fused))
        return self.madlc_alpha.to(dtype=spatial.dtype) * refined


# =========================================================================
# Spatially Enhanced Feed-Forward Network (SEFN)
# =========================================================================

class FeedForward(nn.Module):
    """
    Spatially Enhanced Feed-Forward Network (SEFN) fusing multi-scale
    spatial context via avg pooling, optional MADLC local branch, and gating.
    """
    def __init__(self, dim, ffn_expansion_factor=2, bias=False, enable_madlc=False):
        super().__init__()
        self.enable_madlc = enable_madlc
        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.fusion = nn.Conv2d(hidden_features + dim, hidden_features, kernel_size=1, bias=bias)
        self.dwconv_afterfusion = nn.Conv2d(
            hidden_features, hidden_features, kernel_size=3, stride=1, padding=1,
            groups=hidden_features, bias=bias
        )
        self.dwconv = nn.Conv2d(
            hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
            groups=hidden_features * 2, bias=bias
        )
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True),
            LayerNorm(dim, 'WithBias'),
            nn.ReLU(inplace=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True),
            LayerNorm(dim, 'WithBias'),
            nn.ReLU(inplace=False)
        )
        self.upsample = nn.Upsample(scale_factor=2)

        if self.enable_madlc:
            self.madlc = MADLC(dim)

    def forward(self, x, spatial, mask=None):
        x = self.project_in(x)

        # Spatial multi-scale branch
        y = self.avg_pool(spatial)
        y = self.conv(y)
        y = self.upsample(y)

        # Parallel mask-adaptive local refinement branch inside SEFN
        if self.enable_madlc:
            y = y + self.madlc(spatial, mask)

        # Gated depthwise fusion
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x1 = self.fusion(torch.cat((x1, y), dim=1))
        x1 = self.dwconv_afterfusion(x1)

        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


# =========================================================================
# ICEM-DBA Transformer Block
# =========================================================================

class ICEM_DBATransformerBlock(nn.Module):
    """
    Transformer Block utilizing ICEM_DBAMambaLayer (MACG + DIG-SM + LC-VER + DBA-T + SSM)
    and SEFN (Spatially Enhanced Feed-Forward Network, optionally augmented with MADLC).
    """
    def __init__(self, dim, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias',
                 d_state=16, inner_rank=32, d_key=16, enable_madlc=False):
        super().__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = ICEM_DBAMambaLayer(
            dim=dim,
            d_state=d_state,
            inner_rank=inner_rank,
            d_key=d_key
        )
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(
            dim,
            ffn_expansion_factor=ffn_expansion_factor,
            bias=bias,
            enable_madlc=enable_madlc
        )

    def forward(self, x, pos=None, mask=None):
        """
        Supports both direct tensor signature forward(x, pos, mask)
        and legacy dictionary signature forward({0: x, 1: pos, 2: mask}).
        """
        is_dict = isinstance(x, dict)
        if is_dict:
            x, pos, mask = x[0], x[1], x[2]

        x_spatial = x

        # 1. ICEM-DBA Mamba Layer with Skip Connection
        x = x + self.attn(self.norm1(x), pos, mask)

        # 2. Spatially Enhanced Feed-Forward Network with Skip Connection
        x = x + self.ffn(self.norm2(x), x_spatial, mask=mask)

        if is_dict:
            return {0: x, 1: pos, 2: mask}
        return x
