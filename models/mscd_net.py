"""
MSCD-Net - Main Architecture:

Based on: Wang et al., "MSCD-Net: From Unimodal to Multimodal Semantic
Change Detection", IEEE TGRS 2025.

Two operating modes:

mode="pretrain"  (DFC2020, multimodal semantic segmentation, no temporal axis)
    Input:  SAR [B,2,H,W]  +  RGB [B,3,H,W]
    Output: {"seg": [B, num_classes_pretrain, H, W]}

    E_X(SAR), E_Y(RGB)  ->  MFB  ->  MSD  ->  LSS Predictor

mode="finetune"  (SECOND, bi-temporal SCD, unimodal RGB)
    Input:  img1 [B,3,H,W] (T1)  +  img2 [B,3,H,W] (T2)
    Output: {"seg1": [B,Nc,H,W], "seg2": [B,Nc,H,W], "bc": [B,1,H,W]}

    For each time step t (weights shared between t1 and t2 -> Siamese):
        F_t  = MFB( E_X(I_t), E_Y(I_t) )
        f0_t, f1_t = MSD(F_t)
        M_S^t = LSS(f0_t)
    Differences:
        D = SDM( (F_1,F_2), (f1_1,f1_2), (f0_1,f0_2) )
        M_BC = BC Predictor(D)

    Since SECOND has a single modality (optical), both encoder branches
    receive the same RGB image: E_Y keeps the weights learned on Sentinel-2
    in DFC2020, and E_X (which processed SAR during pretraining) is
    re-initialized with ImageNet (see "Limitations" in the report). This way
    the pretrained MFB and MSD are reused in the same role they had in DFC2020.

    The derived maps (M_SCA^t, M_SC) are obtained with `derive_scd_maps`.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

IGNORE_INDEX = 255


class ResConvBlock(nn.Module):
    """
    Residual Convolutional Block: 2x Conv3x3 + BN + ReLU with shortcut.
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
        pretrained  (bool): IF we want to use pre-trained weights (ImageNet).
            If in_channels != 3, conv1 is randomly re-initialized.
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


# MFB - Multimodal Fusion Block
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

    Note: it is called with need_weights=False so that PyTorch uses
    scaled_dot_product_attention (memory-efficient kernels). The result is
    mathematically identical, but the HWxHW matrix is never materialized,
    which is essential for 512x512 images (4096 tokens at scale 1/8).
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
        out, _ = self.attn(query=a, key=a, value=b, need_weights=False)
        return out.permute(0, 2, 1).reshape(B, C, H, W)


# MFB
class MultimodalFusionBlock(nn.Module):
    """
    mfb: fusion of two modal features.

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
        """Interpolates f3, f4 to the size of f2 and concatenates them."""
        size = f2.shape[-2:]
        f3u = F.interpolate(f3, size=size, mode="bilinear", align_corners=False)
        f4u = F.interpolate(f4, size=size, mode="bilinear", align_corners=False)
        return torch.cat([f2, f3u, f4u], dim=1)

    def forward(self, feats_a: tuple, feats_b: tuple) -> torch.Tensor:
        """
        feats_a, feats_b: tuples (f1, f2, f3, f4) from the encoder.
        Returns: fused tensor [B, out_ch, H/8, W/8].
        """
        _, fa2, fa3, fa4 = feats_a
        _, fb2, fb3, fb4 = feats_b

        ma = self.conv_a(self._merge_scales(fa2, fa3, fa4))  # [B, fuse_ch, H/8, W/8]
        mb = self.conv_b(self._merge_scales(fb2, fb3, fb4))

        fused = torch.cat([self.cab_a2b(ma, mb), self.cab_b2a(mb, ma)], dim=1)
        return self.conv_out(fused)  # [B, out_ch, H/8, W/8]


# MSD - Multimodal Semantic Distillation
class MultimodalSemanticDistillation(nn.Module):
    """
    MSD: distils high quality semantic features at multiple scales.

    Input:  F_fused  [B, in_ch,  H/8, W/8]
    Output:
        f0  [B, out_ch,  H/2, W/2]   ->  for LSS Predictor and SDM
        f1  [B, mid_ch,  H/4, W/4]   ->  for SDM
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


# SDM - Semantic Difference Modeling (sólo fine-tune)
class WindowSelfAttention(nn.Module):
    """
    Self-attention over local windows (semantic-aware attention of the SDD).

    Windows can be shifted by half their size (shift=True) using padding, so
    that two consecutive blocks (without and with shift) cover overlapping
    windows, as described in the paper ("overlapping windows").
    """

    def __init__(self, channels: int, window: int = 8, heads: int = 4, shift=False):
        super().__init__()
        while channels % heads != 0:
            heads -= 1
        self.heads = heads
        self.window = window
        self.shift = shift
        self.norm = nn.GroupNorm(1, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        ws = self.window
        off = ws // 2 if self.shift else 0
        # padding para que H y W sean múltiplos de la ventana (y desplazamiento)
        pad_t, pad_l = off, off
        pad_b = (-(H + pad_t)) % ws
        pad_r = (-(W + pad_l)) % ws
        qkv = self.qkv(self.norm(x))
        qkv = F.pad(qkv, (pad_l, pad_r, pad_t, pad_b))
        Hp, Wp = qkv.shape[-2:]
        nh, nw = Hp // ws, Wp // ws
        d = C // self.heads

        # [B, 3C, Hp, Wp] -> [3, B*nW, heads, ws*ws, d]
        qkv = qkv.reshape(B, 3, self.heads, d, nh, ws, nw, ws)
        qkv = qkv.permute(1, 0, 4, 6, 2, 5, 7, 3).reshape(
            3, B * nh * nw, self.heads, ws * ws, d
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v)  # [B*nW, heads, ws*ws, d]

        out = out.reshape(B, nh, nw, self.heads, ws, ws, d)
        out = out.permute(0, 3, 6, 1, 4, 2, 5).reshape(B, C, Hp, Wp)
        out = out[:, :, pad_t : pad_t + H, pad_l : pad_l + W]
        return x + self.proj(out)


class SDDBlock(nn.Module):
    """
    Semantic Difference Decoder block (Transformer-like structure):
        multilayer embedding -> SAA (windows) x2 (regular + shifted)
        + shortcut with linear projection (LP) -> refinement ConvBlock.
    """

    def __init__(self, in_ch: int, out_ch: int, window: int = 8, heads: int = 4):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.saa = nn.Sequential(
            WindowSelfAttention(out_ch, window, heads, shift=False),
            WindowSelfAttention(out_ch, window, heads, shift=True),
        )
        self.lp = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.refine = ConvBlock(out_ch, out_ch, n=1)

    def forward(self, x):
        return self.refine(self.saa(self.embed(x)) + self.lp(x))


class SemanticDifferenceModeling(nn.Module):
    """
    SDM: combines (by difference + concatenation) the bi-temporal features
    at three scales and decodes them with SDD blocks.

        scale 1/8: F_t   (MFB, 256 ch)
        scale 1/4: f1_t  (MSD, 128 ch)
        scale 1/2: f0_t  (MSD,  64 ch)

    Output: difference feature [B, out_ch, H/2, W/2]
    """

    def __init__(
        self,
        ch8: int = 256,
        ch4: int = 128,
        ch2: int = 64,
        out_ch: int = 64,
        window: int = 8,
    ):
        super().__init__()
        self.diff8 = ConvBlock(3 * ch8, 128, n=1)
        self.diff4 = ConvBlock(3 * ch4, 64, n=1)
        self.diff2 = ConvBlock(3 * ch2, 32, n=1)

        self.sdd8 = SDDBlock(128, 128, window=window)
        self.sdd4 = SDDBlock(128 + 64, 64, window=window)
        self.fuse2 = ConvBlock(64 + 32, out_ch, n=1)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    @staticmethod
    def _combine(a, b):
        # diferencia absoluta + ambas características (conserva la dirección T1->T2)
        return torch.cat([torch.abs(a - b), a, b], dim=1)

    def forward(self, feats8, feats4, feats2):
        d8 = self.sdd8(self.diff8(self._combine(*feats8)))  # [B,128,H/8]
        d4 = self.diff4(self._combine(*feats4))  # [B, 64,H/4]
        d4 = self.sdd4(torch.cat([self.up(d8), d4], dim=1))  # [B, 64,H/4]
        d2 = self.diff2(self._combine(*feats2))  # [B, 32,H/2]
        return self.fuse2(torch.cat([self.up(d4), d2], dim=1))  # [B,out,H/2]


# MSCD-Net
class MSCDNet(nn.Module):
    """
    MSCD-Net: Multimodal Semantic Change Detection Network.

    Args:
        num_classes_pretrain   (int): Classes for DFC2020 (8).
        sar_channels           (int): SAR channels (2 for VV+VH).
        rgb_channels           (int): Optical channels (3 for RGB).
        mode                   (str): 'pretrain' | 'finetune'.
        num_classes_finetune   (int): SECOND semantic classes (6, excluding "no change").
        imagenet_init         (bool): Initialize the encoders with ImageNet.
            In 'finetune' both encoders receive RGB, so both can use ImageNet;
            `load_dfc2020_pretrain` then overwrites the transferred modules.
        shared_semantic_branch (bool): (finetune) use the same MSD + LSS for T1
            and T2 (Siamese). If False, separate branches msd_t2/lss_t2 are created.

    Compatibility note: in 'pretrain' mode the state_dict is identical to the
    previous version, so existing checkpoints load with strict=True.
    """

    def __init__(
        self,
        num_classes_pretrain: int = 10,
        sar_channels: int = 2,
        rgb_channels: int = 3,
        mode: str = "pretrain",
        num_classes_finetune: int = 6,
        imagenet_init: bool = False,
        shared_semantic_branch: bool = True,
        sdm_window: int = 8,
    ):
        super().__init__()
        assert mode in ("pretrain", "finetune"), f"mode desconocido: {mode}"

        self.num_classes_pretrain = num_classes_pretrain
        self.num_classes_finetune = num_classes_finetune
        self.mode = mode
        self.shared_semantic_branch = shared_semantic_branch

        # Encoders
        # encoder_x: SAR en pretrain / RGB (ImageNet) en finetune
        self.encoder_x = Encoder(
            in_channels=sar_channels if mode == "pretrain" else rgb_channels,
            pretrained=imagenet_init,
        )
        # encoder_y: óptico en ambos modos
        self.encoder_y = Encoder(in_channels=rgb_channels, pretrained=imagenet_init)

        # MFB
        self.mfb = MultimodalFusionBlock(ch2=128, ch3=256, ch4=512, out_ch=256)

        num_cls = num_classes_pretrain if mode == "pretrain" else num_classes_finetune

        # MSD + LSS
        self.msd_t1 = MultimodalSemanticDistillation(in_ch=256, mid_ch=128, out_ch=64)
        self.lss_t1 = LSSPredictor(in_ch=64, num_classes=num_cls)
        if mode == "pretrain" or not shared_semantic_branch:
            # (en pretrain se conservan para compatibilidad con checkpoints viejos)
            self.msd_t2 = MultimodalSemanticDistillation(
                in_ch=256, mid_ch=128, out_ch=64
            )
            self.lss_t2 = LSSPredictor(in_ch=64, num_classes=num_cls)

        # Módulos exclusivos del fine-tune
        if mode == "finetune":
            self.sdm = SemanticDifferenceModeling(
                ch8=256, ch4=128, ch2=64, out_ch=64, window=sdm_window
            )
            self.bc_head = LSSPredictor(in_ch=64, num_classes=1)

        num_params = sum(p.numel() for p in self.parameters()) / 1e6
        print(
            f"[MSCDNet] mode='{mode}' | "
            f"classes={num_cls} | imagenet_init={imagenet_init} | "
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

    def _fuse(self, img: torch.Tensor) -> torch.Tensor:
        """F_t = MFB(E_X(I_t), E_Y(I_t))."""
        return self.mfb(self.encoder_x(img), self.encoder_y(img))

    def _forward_finetune(self, img1: torch.Tensor, img2: torch.Tensor) -> dict:
        """
        Mode: Semantic Change Detection (SECOND).

        Inputs:
            img1, img2 [B, 3, H, W]
        Output:
            seg1, seg2 [B, num_classes_finetune, H, W]  (LSS logits)
            bc         [B, 1, H, W]                      (binary change logits)
        """
        size = img1.shape[-2:]
        F1, F2 = self._fuse(img1), self._fuse(img2)

        msd2 = self.msd_t1 if self.shared_semantic_branch else self.msd_t2
        lss2 = self.lss_t1 if self.shared_semantic_branch else self.lss_t2

        f0_1, f1_1 = self.msd_t1(F1)
        f0_2, f1_2 = msd2(F2)

        seg1 = self.lss_t1(f0_1, size)
        seg2 = lss2(f0_2, size)

        diff = self.sdm((F1, F2), (f1_1, f1_2), (f0_1, f0_2))
        bc = self.bc_head(diff, size)

        return {"seg1": seg1, "seg2": seg2, "bc": bc}

    def forward(self, **kwargs) -> dict:
        if self.mode == "pretrain":
            return self._forward_pretrain(kwargs["sar"], kwargs["rgb"])
        return self._forward_finetune(kwargs["img1"], kwargs["img2"])

    # -- #
    def transferable_modules(self) -> list[str]:
        """Modules that receive weights from the DFC2020 pretraining."""
        mods = ["encoder_y", "mfb", "msd_t1"]
        if hasattr(self, "msd_t2") and self.mode == "finetune":
            mods.append("msd_t2")
        return mods


# Utilidades de fine-tune
@torch.no_grad()
def derive_scd_maps(outputs: dict, threshold: float = 0.5) -> dict:
    """
    Computes, from the model outputs in finetune mode:

        bc   [B,H,W] {0,1}     : M_BC (binary change)
        sem1 [B,H,W] 0..Nc-1   : M_S^1 (full segmentation at T1)
        sem2 [B,H,W] 0..Nc-1   : M_S^2
        sca1 [B,H,W] 0..Nc     : M_SCA^1  (0 = no change, k+1 = class k)
        sca2 [B,H,W] 0..Nc     : M_SCA^2
        sc   [B,H,W] 0..Nc^2   : M_SC (0 = no change, c1*Nc + c2 + 1 = transition)

    sca1/sca2 use the same format as the SECOND labels and are the maps used
    to compute OA, mIoU, SeK and Fscd.
    """
    nc = outputs["seg1"].shape[1]
    bc = (torch.sigmoid(outputs["bc"][:, 0]) > threshold).long()
    sem1 = outputs["seg1"].argmax(1)
    sem2 = outputs["seg2"].argmax(1)
    sca1 = (sem1 + 1) * bc
    sca2 = (sem2 + 1) * bc
    sc = (sem1 * nc + sem2 + 1) * bc
    return {"bc": bc, "sem1": sem1, "sem2": sem2, "sca1": sca1, "sca2": sca2, "sc": sc}


def load_dfc2020_pretrain(
    model: MSCDNet,
    ckpt_path: str,
    encoder_x_init: str = "imagenet",
    verbose: bool = True,
) -> list[str]:
    """
    Transfers the DFC2020 pretraining weights to an MSCDNet in 'finetune' mode.

        encoder_y  <- encoder_y  (Sentinel-2 optical)
        mfb        <- mfb
        msd_t1     <- msd_t1     (and msd_t2 <- msd_t1 if branches are not shared)
        lss_*      :  re-initialized (8 DFC2020 classes != 6 SECOND classes)
        sdm, bc    :  new

    encoder_x_init:
        "imagenet"          -> E_X keeps its initialization (ImageNet if
                               imagenet_init=True). Option used in the report.
        "dfc2020_sar_body"  -> additionally copies layer1..layer4 from the SAR
                               encoder (the conv1/bn1 stem is not compatible:
                               2 vs 3 channels).

    Returns: list with the names of the transferred modules.
    """
    assert model.mode == "finetune", "El modelo destino debe estar en modo finetune"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src = ckpt.get("model_state", ckpt)

    own = model.state_dict()
    new_sd = {}
    for k, v in src.items():
        targets = []
        if k.startswith(("encoder_y.", "mfb.")):
            targets = [k]
        elif k.startswith("msd_t1."):
            targets = [k]
            if hasattr(model, "msd_t2"):
                targets.append("msd_t2." + k[len("msd_t1.") :])
        elif (
            k.startswith("encoder_x.")
            and encoder_x_init == "dfc2020_sar_body"
            and not k.startswith("encoder_x.stem.")
        ):
            targets = [k]
        for t in targets:
            if t in own and own[t].shape == v.shape:
                new_sd[t] = v

    _missing, unexpected = model.load_state_dict(new_sd, strict=False)
    assert not unexpected, unexpected

    transferred = sorted({k.split(".")[0] for k in new_sd})
    if verbose:
        print(
            f"[Transfer] {len(new_sd)} tensores cargados desde {ckpt_path}\n"
            f"           módulos transferidos: {transferred}\n"
            f"           (época del checkpoint: {ckpt.get('epoch', '?')}, "
            f"métrica: {ckpt.get('metric', '?')})"
        )
    return transferred
