"""
PRMNet core implementation
==========================
"""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.fft
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

try:
    from mamba_ssm import Mamba
except ImportError as exc:
    raise ImportError(
        "mamba_ssm is required for PRMNet. Install it with: pip install mamba-ssm"
    ) from exc


@dataclass
class PRMNetConfig:


    # Data / model
    num_classes: int = 10
    input_channels: int = 3
    feature_dim: int = 256

    # RP-Mamba
    mamba_d_state: int = 16
    mamba_d_conv: int = 4
    mamba_expand: int = 2

    # Boundary-aware refiner
    refiner_hidden_dim: int = 256
    refiner_layers: int = 4
    refiner_dropout: float = 0.10
    softmax_temperature: float = 0.5

    # Training settings reported in the manuscript
    edge_loss_weight: float = 5.0
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 4
    epochs: int = 100

    # Runtime
    pretrained_backbone: bool = True
    random_seed: int = 42


def set_seed(seed: int = 42) -> None:

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PhaseRectifiedMambaBlock(nn.Module):

    def __init__(
        self,
        dim: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)

        self.rectifier = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Linear(dim, dim)

    @staticmethod
    def extract_phase_structure(x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        with torch.cuda.amp.autocast(enabled=False):
            x_fp32 = x.float()
            x_fft = torch.fft.rfft2(x_fp32, norm="ortho")
            phase = torch.angle(x_fft)
            unit_amp = torch.ones_like(torch.abs(x_fft))
            x_recon = torch.polar(unit_amp, phase)
            x_struct = torch.fft.irfft2(x_recon, s=(h, w), norm="ortho")
        return x_struct.to(dtype=x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape

        struct_feat = self.extract_phase_structure(x)
        x_seq = x.flatten(2).transpose(1, 2)
        struct_seq = struct_feat.flatten(2).transpose(1, 2)

        mamba_out = self.mamba(self.norm(x_seq))
        gate = self.rectifier(torch.cat([mamba_out, struct_seq], dim=-1))
        rectified = mamba_out * gate + mamba_out

        out = self.out_proj(rectified).transpose(1, 2).reshape(batch, channels, height, width)
        return x + out


class ResNetFPNEncoder(nn.Module):


    def __init__(self, output_dim: int = 256, pretrained: bool = True) -> None:
        super().__init__()

        if pretrained:
            try:
                weights = models.ResNet50_Weights.DEFAULT
                resnet = models.resnet50(weights=weights)
            except AttributeError:
                resnet = models.resnet50(pretrained=True)
        else:
            try:
                resnet = models.resnet50(weights=None)
            except TypeError:
                resnet = models.resnet50(pretrained=False)

        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1  # 256 channels, 1/4 resolution
        self.layer2 = resnet.layer2  # 512 channels, 1/8 resolution
        self.layer3 = resnet.layer3  # 1024 channels, 1/16 resolution
        self.layer4 = resnet.layer4  # 2048 channels, 1/32 resolution

        self.fpn1 = nn.Conv2d(256, 64, kernel_size=1)
        self.fpn2 = nn.Conv2d(512, 64, kernel_size=1)
        self.fpn3 = nn.Conv2d(1024, 64, kernel_size=1)
        self.fpn4 = nn.Conv2d(2048, 64, kernel_size=1)

        self.fusion = nn.Sequential(
            nn.Conv2d(64 * 4, output_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.stem(x)
        x1 = self.layer1(x0)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        target_size = x1.shape[-2:]
        f1 = self.fpn1(x1)
        f2 = F.interpolate(self.fpn2(x2), size=target_size, mode="bilinear", align_corners=True)
        f3 = F.interpolate(self.fpn3(x3), size=target_size, mode="bilinear", align_corners=True)
        f4 = F.interpolate(self.fpn4(x4), size=target_size, mode="bilinear", align_corners=True)

        return self.fusion(torch.cat([f1, f2, f3, f4], dim=1))


class BoundaryAwareMLPRefiner(nn.Module):


    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        hidden_dim: int = 256,
        layers: int = 4,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()

        blocks = [
            nn.Conv2d(input_channels + num_classes, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.LeakyReLU(0.1, inplace=True),
        ]
        for _ in range(layers):
            blocks.extend(
                [
                    nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
                    nn.BatchNorm2d(hidden_dim),
                    nn.LeakyReLU(0.1, inplace=True),
                    nn.Dropout2d(p=dropout),
                ]
            )
        self.refiner = nn.Sequential(*blocks)
        self.residual_head = nn.Conv2d(hidden_dim, num_classes, kernel_size=1)
        self.edge_head = nn.Sequential(
            nn.Conv2d(hidden_dim, 64, kernel_size=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, image: torch.Tensor, coarse_prob: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        refine_input = torch.cat([image, coarse_prob], dim=1)
        feat = self.refiner(refine_input)
        residual_logits = self.residual_head(feat)
        edge_logits = self.edge_head(feat)
        return residual_logits, edge_logits


class PRMNet(nn.Module):


    def __init__(self, cfg: PRMNetConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or PRMNetConfig()

        self.backbone = ResNetFPNEncoder(
            output_dim=self.cfg.feature_dim,
            pretrained=self.cfg.pretrained_backbone,
        )
        self.rp_mamba = PhaseRectifiedMambaBlock(
            dim=self.cfg.feature_dim,
            d_state=self.cfg.mamba_d_state,
            d_conv=self.cfg.mamba_d_conv,
            expand=self.cfg.mamba_expand,
        )
        self.cls_head = nn.Conv2d(self.cfg.feature_dim, self.cfg.num_classes, kernel_size=1)
        self.refiner = BoundaryAwareMLPRefiner(
            input_channels=self.cfg.input_channels,
            num_classes=self.cfg.num_classes,
            hidden_dim=self.cfg.refiner_hidden_dim,
            layers=self.cfg.refiner_layers,
            dropout=self.cfg.refiner_dropout,
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        _, _, height, width = x.shape

        feat = self.backbone(x)
        feat = self.rp_mamba(feat)

        feat_up = F.interpolate(feat, size=(height, width), mode="bilinear", align_corners=True)
        coarse_logits = self.cls_head(feat_up)
        coarse_prob = F.softmax(coarse_logits / self.cfg.softmax_temperature, dim=1)

        residual_logits, edge_logits = self.refiner(x, coarse_prob)
        final_logits = coarse_logits + residual_logits

        return {
            "logits": final_logits,
            "edge_logits": edge_logits,
            "coarse_logits": coarse_logits,
        }


def label_to_edge_target(labels: torch.Tensor) -> torch.Tensor:

    if labels.ndim != 3:
        raise ValueError("labels must have shape [B, H, W].")

    edge = torch.zeros_like(labels, dtype=torch.float32)
    edge[:, :, 1:] = torch.maximum(edge[:, :, 1:], (labels[:, :, 1:] != labels[:, :, :-1]).float())
    edge[:, :, :-1] = torch.maximum(edge[:, :, :-1], (labels[:, :, 1:] != labels[:, :, :-1]).float())
    edge[:, 1:, :] = torch.maximum(edge[:, 1:, :], (labels[:, 1:, :] != labels[:, :-1, :]).float())
    edge[:, :-1, :] = torch.maximum(edge[:, :-1, :], (labels[:, 1:, :] != labels[:, :-1, :]).float())
    return edge.unsqueeze(1)


class PRMNetLoss(nn.Module):


    def __init__(self, edge_weight: float = 5.0, edge_pos_weight: float = 5.0) -> None:
        super().__init__()
        self.edge_weight = edge_weight
        self.register_buffer("edge_pos_weight", torch.tensor(float(edge_pos_weight)))

    def forward(self, outputs: Dict[str, torch.Tensor], labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = outputs["logits"]
        edge_logits = outputs["edge_logits"]

        loss_ce = F.cross_entropy(logits, labels.long())
        edge_target = label_to_edge_target(labels.long()).to(edge_logits.device)
        pos_weight = self.edge_pos_weight.to(edge_logits.device)
        loss_edge = F.binary_cross_entropy_with_logits(
            edge_logits,
            edge_target,
            pos_weight=pos_weight,
        )
        loss_total = loss_ce + self.edge_weight * loss_edge

        return {
            "loss": loss_total,
            "loss_ce": loss_ce,
            "loss_edge": loss_edge,
        }


def build_optimizer_and_scheduler(
    model: nn.Module,
    cfg: PRMNetConfig,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.CosineAnnealingLR]:

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    return optimizer, scheduler


def count_trainable_parameters(model: nn.Module) -> int:

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PRMNet core implementation smoke test.")
    parser.add_argument("--num-classes", type=int, default=10, help="Number of land-cover classes.")
    parser.add_argument("--image-size", type=int, default=256, help="Input patch size for the smoke test.")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size for the smoke test.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet-pretrained ResNet-50 weights.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    cfg = PRMNetConfig(
        num_classes=args.num_classes,
        pretrained_backbone=not args.no_pretrained,
    )
    set_seed(cfg.random_seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = PRMNet(cfg).to(device)
    criterion = PRMNetLoss(edge_weight=cfg.edge_loss_weight)

    dummy_x = torch.randn(args.batch_size, cfg.input_channels, args.image_size, args.image_size, device=device)
    dummy_y = torch.randint(0, cfg.num_classes, (args.batch_size, args.image_size, args.image_size), device=device)

    outputs = model(dummy_x)
    losses = criterion(outputs, dummy_y)

    print("PRMNet initialized successfully.")
    print(f"Configuration: {asdict(cfg)}")
    print(f"Trainable parameters: {count_trainable_parameters(model) / 1e6:.2f} M")
    print(f"Final logits shape:  {tuple(outputs['logits'].shape)}")
    print(f"Edge logits shape:   {tuple(outputs['edge_logits'].shape)}")
    print(f"Coarse logits shape: {tuple(outputs['coarse_logits'].shape)}")
    print(
        "Loss check: "
        f"total={losses['loss'].item():.4f}, "
        f"CE={losses['loss_ce'].item():.4f}, "
        f"Edge={losses['loss_edge'].item():.4f}"
    )


if __name__ == "__main__":
    main()
