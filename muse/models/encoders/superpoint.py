import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def _seed_proj_(linear: nn.Linear, seed: int) -> None:
    """Re-initialise nn.Linear with Uniform(-b, b) where b=1/sqrt(in_features),
    using an isolated Generator so the result is independent of the global
    RNG state at construction time."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    bound = 1.0 / math.sqrt(linear.in_features)
    with torch.no_grad():
        linear.weight.copy_(
            torch.empty_like(linear.weight, device="cpu").uniform_(-bound, bound, generator=gen)
        )
        if linear.bias is not None:
            linear.bias.copy_(
                torch.empty_like(linear.bias, device="cpu").uniform_(-bound, bound, generator=gen)
            )

# Repo-relative default; can be overridden by passing `superpoint_ckpt_path` to
# the constructor or by setting the `SUPERPOINT_CKPT_PATH` env var.
_DEFAULT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "superpoint",
    "superpoint_v1.pth",
)
DEFAULT_SUPERPOINT_CKPT_PATH = os.environ.get("SUPERPOINT_CKPT_PATH", _DEFAULT)


class SuperPointNet(nn.Module):
    """SuperPoint network (MagicLeap implementation) – produces interest point scores and descriptors.

    Input:  (B, 1, H, W) grayscale, values in [0, 1].
    Output: semi (B, 65, H/8, W/8), desc (B, 256, H/8, W/8) — per-pixel L2-normalised.
    """
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv1a = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1)
        self.conv1b = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.conv2a = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.conv2b = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.conv3a = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.conv3b = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.conv4a = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.conv4b = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.convPa = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.convPb = nn.Conv2d(256, 65, kernel_size=1, stride=1, padding=0)
        self.convDa = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.convDb = nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.relu(self.conv1a(x)); x = self.relu(self.conv1b(x))
        x = self.pool(x)
        x = self.relu(self.conv2a(x)); x = self.relu(self.conv2b(x))
        x = self.pool(x)
        x = self.relu(self.conv3a(x)); x = self.relu(self.conv3b(x))
        x = self.pool(x)
        x = self.relu(self.conv4a(x)); x = self.relu(self.conv4b(x))
        semi = self.relu(self.convPa(x))
        semi = self.convPb(semi)
        desc = self.relu(self.convDa(x))
        desc = self.convDb(desc)
        dn = torch.norm(desc, p=2, dim=1, keepdim=True)
        desc = desc / (dn + 1e-8)
        return semi, desc


class ImageEncoderSuperPoint(nn.Module):
    """SuperPoint-based image-feature encoder.

    Input contract
    --------------
    Grayscale tensor(s) of shape (B, 1, H, W) in [0, 1]. H and W must be
    divisible by 8 (SuperPoint downsamples 3× via MaxPool2d).

    Modes
    -----
    Mono   — `forward(img0)`           returns (B, 256) global avg of desc.
    Stereo — `forward(img0, img1)`     concats avg-pooled descriptors of both
             views, then projects 512→256 via the (frozen-seed) `self.proj`.
    """
    def __init__(self, superpoint_ckpt_path=DEFAULT_SUPERPOINT_CKPT_PATH, proj_seed=0):
        super().__init__()
        self.superpoint = SuperPointNet()
        checkpoint = torch.load(superpoint_ckpt_path, map_location="cpu")
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            self.superpoint.load_state_dict(checkpoint["state_dict"])
        else:
            self.superpoint.load_state_dict(checkpoint)
        self.superpoint.eval()
        for p in self.superpoint.parameters():
            p.requires_grad = False
        # Used only by the stereo path. Deterministically initialised so two
        # processes / machines produce byte-identical features.
        self.proj = nn.Linear(512, 256)
        _seed_proj_(self.proj, proj_seed)

    def _embed(self, img):
        """SuperPoint forward + spatial avg-pool → (B, 256) per image."""
        if img.dim() != 4 or img.size(1) != 1:
            raise ValueError(f"expected (B,1,H,W) grayscale, got {tuple(img.shape)}")
        _, desc = self.superpoint(img)                                        # (B, 256, H/8, W/8)
        return F.adaptive_avg_pool2d(desc, 1).reshape(img.size(0), -1)        # (B, 256)

    def forward(self, img0, img1=None):
        feat0 = self._embed(img0)
        if img1 is None:
            return feat0                                                      # mono: (B, 256)
        feat1 = self._embed(img1)
        return self.proj(torch.cat([feat0, feat1], dim=1))                    # stereo: (B, 256)
