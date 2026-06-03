"""
MSDC-Net - Main Architecture:

Based on: Wang et al., "MSCD-Net: From Unimodal to Multimodal Semantic
Change Detection", IEEE TGRS 2025.

By now, training only on:
LSS branch:
    Input: SAR [B,2,H,W]  +  RGB [B,3,H,W]
    Output:   seg [B, num_classes_pretrain, H, W]

    Encoder (×2 Siamese)  ->  MFB  ->  MSD  ->  LSS Predictor
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ResConvBlock(nn.Module):
    """
    Residual Convolutional Block: 2× Conv3×3 + BN + ReLU with shortcut.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.body(x) + self.skip(x))


class ConvBlock(nn.Module):
    """
    Stack N ResConvBlocks + BN + ReLU (papper structure).
    """

    def __init__(self, in_ch: int, out_ch: int, n: int = 2):
        super().__init__()
        layers = [ResConvBlock(in_ch, out_ch)]
        for _ in range(n - 1):
            layers.append(ResConvBlock(out_ch, out_ch))
        layers += [nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    """
    Encoder based on ResNet-34 Siamese architecture.
    Extract 4 scale features [H/4, H/8, H/16, H/32]. I.e. 4 channels:
    [64, 128, 256, 512].

    Args:
        in_channels (int):  Input channels (3=RGB, 2=SAR).
        pretrained  (bool): IF we want to use pre-trained weights.
    """

    def __init__(self, in_channels: int = 3, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet34(weights=weights)

        if in_channels != 3:
            # Reemplazar conv1 para canales distintos a 3 (ej. SAR con 2 canales)
            resnet.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )

        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1  # salida: [B,  64, H/4,  W/4]
        self.layer2 = resnet.layer2  # salida: [B, 128, H/8,  W/8]
        self.layer3 = resnet.layer3  # salida: [B, 256, H/16, W/16]
        self.layer4 = resnet.layer4  # salida: [B, 512, H/32, W/32]

    def forward(self, x):
        x = self.stem(x)
        f1 = self.layer1(x)  # escala 1/4
        f2 = self.layer2(f1)  # escala 1/8
        f3 = self.layer3(f2)  # escala 1/16
        f4 = self.layer4(f3)  # escala 1/32
        return f1, f2, f3, f4


# MFB — Multimodal Fusion Block
class CrossAttentionBlock(nn.Module):
    """
    It should be noted that the attention mechanism in CAB
    is not a vanilla cross-attention. In the CAB, the query Q and
    key K come from the same modality, whereas the value V
    comes from another modality.

        Assimetric Cross-Attention:
            Q, K  <-  A mode (inner correlation)
            V     <-  B mode  (information to retreive)
        -> It retrieves information from B based on inner correlation of A
        We can se that it differs from classic cross-attention modality, where Q comes from A
        and K,V from B.
    """

    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        # num_heads debe dividir channels
        num_heads = min(num_heads, channels)
        while channels % num_heads != 0:
            num_heads -= 1
        self.attn = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads, batch_first=True
        )

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor):
        """feat_a, feat_b: [B, C, H, W]"""
        B, C, H, W = feat_a.shape
        a = feat_a.flatten(2).permute(0, 2, 1)  # [B, HW, C]
        b = feat_b.flatten(2).permute(0, 2, 1)
        out, _ = self.attn(query=a, key=a, value=b)
        return out.permute(0, 2, 1).reshape(B, C, H, W)


# MFB
class MultimodalFusionBlock(nn.Module):
    """
    mfb: fusion of two modal features (or two temporal instances W.I.P)

    Pipeline:
        1. Combine f2, f3, f4 scales from each modality (interpolation + concat)
        2. Reduce channels with convBlock
        3. Bidirectional Cross-attention.
        4. Concat and refine: F_fused [B, out_ch, H/8, W/8]
    """

    def __init__(
        self, ch2: int = 128, ch3: int = 256, ch4: int = 512, out_ch: int = 256
    ):
        super().__init__()
        fuse_ch = out_ch // 2
        combined = ch2 + ch3 + ch4

        self.conv_a = ConvBlock(combined, fuse_ch)
        self.conv_b = ConvBlock(combined, fuse_ch)
        self.cab_a2b = CrossAttentionBlock(fuse_ch)
        self.cab_b2a = CrossAttentionBlock(fuse_ch)
        self.conv_out = ConvBlock(fuse_ch * 2, out_ch)

    @staticmethod
    def _merge_scales(f2, f3, f4):
        """Interpola f3, f4 al tamaño de f2 y concatena."""
        size = f2.shape[-2:]
        f3u = F.interpolate(f3, size=size, mode="bilinear", align_corners=False)
        f4u = F.interpolate(f4, size=size, mode="bilinear", align_corners=False)
        return torch.cat([f2, f3u, f4u], dim=1)

    def forward(self, feats_a: tuple, feats_b: tuple) -> torch.Tensor:
        """
        feats_a, feats_b: tuplas (f1, f2, f3, f4) del encoder.
        Retorna: tensor fusionado [B, out_ch, H/8, W/8].
        """
        _, fa2, fa3, fa4 = feats_a
        _, fb2, fb3, fb4 = feats_b

        ma = self.conv_a(self._merge_scales(fa2, fa3, fa4))  # [B, fuse_ch, H/8, W/8]
        mb = self.conv_b(self._merge_scales(fb2, fb3, fb4))

        fused = torch.cat([self.cab_a2b(ma, mb), self.cab_b2a(mb, ma)], dim=1)
        return self.conv_out(fused)  # [B, out_ch, H/8, W/8]


# MSD — Multimodal Semantic Distillation
class MultimodalSemanticDistillation(nn.Module):
    """
    MSD: distils high quality semantic features at multiple scales.

    Input:  F_fused  [B, in_ch,  H/8, W/8]
    Output:
        f0  [B, out_ch,  H/2, W/2]   ->  for LSS Predictor
        f1  [B, mid_ch,  H/4, W/4]   ->  for SDM (W.I.P.)
    """

    def __init__(self, in_ch: int = 256, mid_ch: int = 128, out_ch: int = 64):
        super().__init__()
        # Stage 1: H/8 -> H/4
        self.s1_conv = ConvBlock(in_ch, mid_ch)
        self.s1_up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        # Stage 2: H/4 -> H/2 (dilated para mayor receptive field)
        self.s2_conv = ConvBlock(mid_ch, out_ch)
        self.s2_dil = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.s2_up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, fused: torch.Tensor):
        f1 = self.s1_up(self.s1_conv(fused))  # [B, mid_ch, H/4, W/4]
        f0 = self.s2_up(self.s2_dil(self.s2_conv(f1)))  # [B, out_ch, H/2, W/2]
        return f0, f1


# LSS Predictor
class LSSPredictor(nn.Module):
    """
    Semantic segmentation head.
    Input: features  MSD [B, in_ch, H/2, W/2]
    Ourput:  logits [B, num_classes, H_orig, W_orig]
    """

    def __init__(self, in_ch: int = 64, num_classes: int = 10):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, num_classes, 1),
        )

    def forward(self, x: torch.Tensor, target_size: tuple) -> torch.Tensor:
        logits = self.head(x)
        return F.interpolate(
            logits, size=target_size, mode="bilinear", align_corners=False
        )


# MSCD-Net
class MSCDNet(nn.Module):
    """
    MSCD-Net: Multimodal Semantic Change Detection Network.

    Args:
        num_classes_pretrain (int): Classes for DFC2020 (8).
        sar_channels         (int): SAR channels (2 for VV+VH).
        rgb_channels         (int): Optical channels (3 for RGB).
        mode                 (str): 'pretrain' | 'finetune' W.I.P..
    """

    def __init__(
        self,
        num_classes_pretrain: int = 10,
        sar_channels: int = 2,
        rgb_channels: int = 3,
        mode: str = "pretrain",
    ):
        super().__init__()

        self.num_classes_pretrain = num_classes_pretrain
        self.mode = mode

        # Encoders Siamese
        # encoder_x: SAR en pretrain / imagen T1 en finetune
        self.encoder_x = Encoder(
            in_channels=sar_channels if mode == "pretrain" else rgb_channels,
            pretrained=False,
        )
        # encoder_y: óptico en pretrain / imagen T2 en finetune
        self.encoder_y = Encoder(in_channels=rgb_channels, pretrained=False)

        # MFB
        self.mfb = MultimodalFusionBlock(ch2=128, ch3=256, ch4=512, out_ch=256)

        # MSD + LSS (dos ramas Siamese, comparten arquitectura)
        self.msd_t1 = MultimodalSemanticDistillation(in_ch=256, mid_ch=128, out_ch=64)
        self.msd_t2 = MultimodalSemanticDistillation(in_ch=256, mid_ch=128, out_ch=64)

        num_cls = num_classes_pretrain
        self.lss_t1 = LSSPredictor(in_ch=64, num_classes=num_cls)
        self.lss_t2 = LSSPredictor(in_ch=64, num_classes=num_cls)

        num_params = sum(p.numel() for p in self.parameters()) / 1e6
        print(
            f"[MSCDNet] mode='{mode}' | "
            f"pretrain_classes={num_classes_pretrain} | "
            f"params={num_params:.1f}MILL"
        )

    def _forward_pretrain(self, sar: torch.Tensor, rgb: torch.Tensor) -> dict:
        """
        Mode: Multimodal Semantic Segmentation.

        Inputs:
            sar [B, 2, H, W]: SAR image (Sentinel-1)
            rgb [B, 3, H, W]: Optical image (Sentinel-2)
        Output:
            {'seg': [B, num_classes_pretrain, H, W]}
        """
        size = rgb.shape[-2:]

        feats_x = self.encoder_x(sar)
        feats_y = self.encoder_y(rgb)

        fused = self.mfb(feats_x, feats_y)
        f0, _ = self.msd_t1(fused)
        seg = self.lss_t1(f0, size)

        return {"seg": seg}

    def forward(self, **kwargs) -> dict:
        return self._forward_pretrain(kwargs["sar"], kwargs["rgb"])
