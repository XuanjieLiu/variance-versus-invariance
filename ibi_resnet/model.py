"""Common continuous autoencoder and the four source supervision protocols."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class ResNetAE(nn.Module):
    """One common initialization, including heads unused by particular arms."""

    def __init__(self):
        super().__init__()
        # Small-image stem. Preserve the full 48 x 32 RGB glyph.
        self.encoder = resnet18(weights=None, num_classes=256)
        self.encoder.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.encoder.maxpool = nn.Identity()
        self.decoder = nn.Sequential(
            nn.Linear(256, 256 * 3 * 2),
            nn.Unflatten(1, (256, 3, 2)),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Tanh(),
        )
        self.content_head = nn.Linear(128, 16)
        self.style_head = nn.Linear(128, 8)
        self.joint_head = nn.Linear(256, 128)

    def encode(self, x):
        return self.encoder(x).chunk(2, dim=1)

    def decode(self, zc, zs):
        return self.decoder(torch.cat((zc, zs), dim=1))

    def forward(self, x):
        zc, zs = self.encode(x)
        return {
            "zc": zc,
            "zs": zs,
            "recon": self.decode(zc, zs),
            "content_logits": self.content_head(zc),
            "style_logits": self.style_head(zs),
            "joint_logits": self.joint_head(torch.cat((zc, zs), dim=1)),
        }


def objective(out, x, c, s, arm):
    """Mean RGB MSE plus unit-weight CE per active head.

    acc requires every supervised target to match. The task differs by arm,
    so cross-arm comparisons should use the same posthoc factor probes.
    """
    recon = F.mse_loss(out["recon"].float(), x.float())
    if arm == "joint":
        logits, target = out["joint_logits"], 8 * c + s
    elif arm in ("content", "factorized", "entangled"):
        logits, target = out["content_logits"], c
    else:
        raise ValueError(f"Unknown IBI supervision arm: {arm}")

    supervised = F.cross_entropy(logits.float(), target)
    correct = logits.detach().argmax(dim=1).eq(target)
    if arm in ("factorized", "entangled"):
        style = out["style_logits"]
        style_target = s if arm == "factorized" else (c + s) % 8
        supervised = supervised + F.cross_entropy(style.float(), style_target)
        correct = correct & style.detach().argmax(dim=1).eq(style_target)
    return {"loss": recon + supervised, "recon": recon,
            "supervised": supervised, "acc": correct.float().mean()}
