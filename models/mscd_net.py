"""
MSCD-Net — Arquitectura principal
===================================
Basado en: Wang et al., "MSCD-Net: From Unimodal to Multimodal Semantic
Change Detection", IEEE TGRS 2025.

Modos:
    'pretrain'  → Solo rama LSS activa.
                  Entradas: SAR [B,2,H,W]  +  RGB [B,3,H,W]
                  Salida:   seg [B, num_classes_pretrain, H, W]

    'finetune'  → Pipeline SCD completo (bi-temporal, unimodal óptico).
                  Entradas: im1 [B,3,H,W]  +  im2 [B,3,H,W]
                  Salidas:  seg_t1, seg_t2, binary_change

Módulos principales (del paper):
    Encoder (×2 Siamese)  →  MFB  →  MSD  →  LSS Predictor
                                    ↓
                                   SDM  →  SCD Predictor  (solo finetune)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# ─────────────────────────────────────────────────────────────────────────────
# BLOQUES BASE
# ─────────────────────────────────────────────────────────────────────────────


class ResConvBlock(nn.Module):
    """Bloque residual convolucional: 2× Conv3×3 + BN + ReLU con shortcut."""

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
    """Apila N ResConvBlocks + BN + ReLU (estructura del paper)."""

    def __init__(self, in_ch: int, out_ch: int, n: int = 2):
        super().__init__()
        layers = [ResConvBlock(in_ch, out_ch)]
        for _ in range(n - 1):
            layers.append(ResConvBlock(out_ch, out_ch))
        layers += [nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


# ─────────────────────────────────────────────────────────────────────────────
# ENCODER — ResNet-34
# ─────────────────────────────────────────────────────────────────────────────


class Encoder(nn.Module):
    """
    Encoder ResNet-34 Siamese.
    Extrae features en 4 escalas: [H/4, H/8, H/16, H/32].
    Canales de salida: [64, 128, 256, 512].

    Args:
        in_channels (int):  Canales de entrada (3=RGB, 2=SAR).
        pretrained  (bool): Usar pesos ImageNet (solo válido para in_channels=3).
    """

    def __init__(self, in_channels: int = 3, pretrained: bool = True):
        super().__init__()
        #por problemas con el certificado se comenta
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet34(weights=weights)

        if in_channels != 3:
            # Reemplazar conv1 para canales distintos a 3 (ej. SAR con 2 canales)
            # No se usan pesos ImageNet aquí — se aprende desde cero en DFC2020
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


# ─────────────────────────────────────────────────────────────────────────────
# MFB — Multimodal Fusion Block
# ─────────────────────────────────────────────────────────────────────────────


class CrossAttentionBlock(nn.Module):
    """
        It should be noted that the attention mechanism in CAB
    is not a vanilla cross-attention. In the CAB, the query Q and
    key K come from the same modality, whereas the value V
    comes from another modality.
        It should be noted that the attention mechanism in CAB
    is not a vanilla cross-attention. In the CAB, the query Q and
    key K come from the same modality, whereas the value V
    comes from another modality.

        Cross-Attention asimétrico del paper:
            Q, K  ←  modalidad A  (correlación propia)
            V     ←  modalidad B  (información a recuperar)
        → Recupera info de B basándose en correlación interna de A.
        (Distinto a la vanilla cross-attention donde Q viene de A y K,V de B.)
        Cross-Attention asimétrico del paper:
            Q, K  ←  modalidad A  (correlación propia)
            V     ←  modalidad B  (información a recuperar)
        → Recupera info de B basándose en correlación interna de A.
        (Distinto a la vanilla cross-attention donde Q viene de A y K,V de B.)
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


class MultimodalFusionBlock(nn.Module):
    """
    MFB: fusiona features de dos modalidades (o dos instantes temporales).

    Pipeline:
        1. Combinar escalas f2, f3, f4 de cada modalidad (interpolación + concat)
        2. Reducir canales con ConvBlock
        3. Cross-attention bidireccional (CAB)
        4. Concatenar y refinar → F_fused [B, out_ch, H/8, W/8]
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


# ─────────────────────────────────────────────────────────────────────────────
# MSD — Multimodal Semantic Distillation
# ─────────────────────────────────────────────────────────────────────────────


class MultimodalSemanticDistillation(nn.Module):
    """
    MSD: destila features semánticas de alta calidad a múltiples escalas.

    Entrada:  F_fused  [B, in_ch,  H/8, W/8]
    Salidas:
        f0  [B, out_ch,  H/2, W/2]   →  para LSS Predictor
        f1  [B, mid_ch,  H/4, W/4]   →  para SDM
    """

    def __init__(self, in_ch: int = 256, mid_ch: int = 128, out_ch: int = 64):
        super().__init__()
        # Stage 1: H/8 → H/4
        self.s1_conv = ConvBlock(in_ch, mid_ch)
        self.s1_up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        # Stage 2: H/4 → H/2 (dilated para mayor receptive field)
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


# ─────────────────────────────────────────────────────────────────────────────
# LSS Predictor
# ─────────────────────────────────────────────────────────────────────────────


class LSSPredictor(nn.Module):
    """
    Cabeza de segmentación semántica.
    Entrada: features MSD [B, in_ch, H/2, W/2]
    Salida:  logits [B, num_classes, H_orig, W_orig]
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


# ─────────────────────────────────────────────────────────────────────────────
# SDD — Semantic Difference Decoder
# ─────────────────────────────────────────────────────────────────────────────


class SemanticDifferenceDecoder(nn.Module):
    """
    SDD: modela conjuntamente features semánticos y de diferencia.
    Usa Semantic-Aware Attention (SAA) con ventanas solapadas + shortcut LP.
    """

    def __init__(self, channels: int):
        super().__init__()
        heads = min(8, channels)
        while channels % heads != 0:
            heads -= 1

        self.embed = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.attn = nn.MultiheadAttention(channels, num_heads=heads, batch_first=True)
        self.lp = nn.Conv2d(channels, channels, 1, bias=False)  # Linear Projection
        self.norm = nn.BatchNorm2d(channels)
        self.mlp = ConvBlock(channels, channels, n=1)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        shortcut = self.lp(x)

        h = self.embed(x).flatten(2).permute(0, 2, 1)  # [B, HW, C]
        h, _ = self.attn(h, h, h)
        h = h.permute(0, 2, 1).reshape(B, C, H, W)

        h = self.mlp(self.norm(h + shortcut))
        return self.up(h)


# ─────────────────────────────────────────────────────────────────────────────
# SDM — Semantic Difference Modeling
# ─────────────────────────────────────────────────────────────────────────────


class SemanticDifferenceModeling(nn.Module):
    """
    SDM: agrega y refina features de diferencia semántica multi-escala.

    Combina (por diferencia y concatenación):
        - f0 de MSD  [B, 64,  H/2, W/2]
        - f1 de MSD  [B, 128, H/4, W/4]
        - fused MFB  [B, 256, H/8, W/8]

    Aplica 3 capas SDD y produce F_CD para el SCD Predictor.
    """

    def __init__(
        self, f0_ch: int = 64, f1_ch: int = 128, fused_ch: int = 256, sdd_ch: int = 256
    ):
        super().__init__()

        # Dimensión de entrada al SDM:
        # Por cada escala → diferencia (×1) + concat (×2) = ×3 canales,
        # luego sumamos las 3 escalas al mismo tamaño (f0_ch + f1_ch + fused_ch) * 3
        in_ch = (f0_ch + f1_ch + fused_ch) * 2  # diff + cat por escala concatenados

        self.merge = ConvBlock(in_ch, sdd_ch)
        self.sdd1 = SemanticDifferenceDecoder(sdd_ch)
        self.sdd2 = SemanticDifferenceDecoder(sdd_ch)
        self.sdd3 = SemanticDifferenceDecoder(sdd_ch)
        self.final = nn.Conv2d(sdd_ch, 64, kernel_size=1)

    def forward(
        self, f0_t1, f1_t1, fused_t1, f0_t2, f1_t2, fused_t2, target_size: tuple
    ) -> torch.Tensor:

        ref = f0_t1.shape[-2:]  # tamaño de referencia (el más grande)

        def up(t):
            return F.interpolate(t, size=ref, mode="bilinear", align_corners=False)

        # Llevar todo al tamaño de f0
        f0_t2_r, f1_t1_r, f1_t2_r = up(f0_t2), up(f1_t1), up(f1_t2)
        ff_t1_r, ff_t2_r = up(fused_t1), up(fused_t2)

        # Diferencias multi-escala
        diff0 = f0_t1 - f0_t2_r
        diff1 = f1_t1_r - f1_t2_r
        difff = ff_t1_r - ff_t2_r

        # Concatenaciones bi-temporales
        cat0 = torch.cat([f0_t1, f0_t2_r], dim=1)
        cat1 = torch.cat([f1_t1_r, f1_t2_r], dim=1)
        catf = torch.cat([ff_t1_r, ff_t2_r], dim=1)

        x = self.merge(torch.cat([diff0, diff1, difff, cat0, cat1, catf], dim=1))
        x = self.sdd3(self.sdd2(self.sdd1(x)))
        x = self.final(x)

        return F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)


# ─────────────────────────────────────────────────────────────────────────────
# MSCD-Net
# ─────────────────────────────────────────────────────────────────────────────


class MSCDNet(nn.Module):
    """
    MSCD-Net: Multimodal Semantic Change Detection Network.

    Args:
        num_classes_pretrain (int): Clases para DFC2020 (10).
        num_classes_finetune (int): Clases para SECOND   (6).
        sar_channels         (int): Canales SAR (2 para VV+VH).
        rgb_channels         (int): Canales ópticos (3 para RGB).
        mode                 (str): 'pretrain' | 'finetune'.
    """

    def __init__(
        self,
        num_classes_pretrain: int = 10,
        num_classes_finetune: int = 6,
        sar_channels: int = 2,
        rgb_channels: int = 3,
        mode: str = "pretrain",
    ):
        super().__init__()

        self.num_classes_pretrain = num_classes_pretrain
        self.num_classes_finetune = num_classes_finetune
        self.mode = mode

        # ── Encoders Siamese ─────────────────────────────────────────────────
        # encoder_x: SAR en pretrain / imagen T1 en finetune
        self.encoder_x = Encoder(
            in_channels=sar_channels if mode == "pretrain" else rgb_channels,
            pretrained=True,
        )
        # encoder_y: óptico en pretrain / imagen T2 en finetune
        self.encoder_y = Encoder(in_channels=rgb_channels, pretrained=True)

        # ── MFB ──────────────────────────────────────────────────────────────
        self.mfb = MultimodalFusionBlock(ch2=128, ch3=256, ch4=512, out_ch=256)

        # ── MSD + LSS (dos ramas Siamese, comparten arquitectura) ────────────
        self.msd_t1 = MultimodalSemanticDistillation(in_ch=256, mid_ch=128, out_ch=64)
        self.msd_t2 = MultimodalSemanticDistillation(in_ch=256, mid_ch=128, out_ch=64)

        num_cls = num_classes_pretrain if mode == "pretrain" else num_classes_finetune
        self.lss_t1 = LSSPredictor(in_ch=64, num_classes=num_cls)
        self.lss_t2 = LSSPredictor(in_ch=64, num_classes=num_cls)

        # ── SDM + SCD Predictor (solo en finetune) ───────────────────────────
        if mode == "finetune":
            self._build_change_modules()

        num_params = sum(p.numel() for p in self.parameters()) / 1e6
        print(
            f"[MSCDNet] mode='{mode}' | "
            f"pretrain_classes={num_classes_pretrain} | "
            f"finetune_classes={num_classes_finetune} | "
            f"params={num_params:.1f}M"
        )

    # ── Construcción de módulos de cambio ────────────────────────────────────

    def _build_change_modules(self):
        self.sdm = SemanticDifferenceModeling(
            f0_ch=64, f1_ch=128, fused_ch=256, sdd_ch=256
        )
        self.scd_predictor = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 2, 1),  # 2 clases: no-cambio / cambio
        )

    # ── Modos de forward ─────────────────────────────────────────────────────

    def _forward_pretrain(self, sar: torch.Tensor, rgb: torch.Tensor) -> dict:
        """
        Modo pretrain: segmentación semántica multimodal (un solo instante).

        Inputs:
            sar [B, 2, H, W]: imagen SAR (Sentinel-1)
            rgb [B, 3, H, W]: imagen óptica (Sentinel-2)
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

    def _forward_finetune(self, im1: torch.Tensor, im2: torch.Tensor) -> dict:
        """
        Modo finetune: SCD completo bi-temporal (unimodal óptico).

        Inputs:
            im1 [B, 3, H, W]: imagen T1
            im2 [B, 3, H, W]: imagen T2
        Outputs:
            {
                'seg_t1':        [B, num_classes_finetune, H, W],
                'seg_t2':        [B, num_classes_finetune, H, W],
                'binary_change': [B, 2, H, W]   (logits no-cambio / cambio)
            }
        """
        size = im1.shape[-2:]

        # Encoders para ambos tiempos
        feats_t1_x = self.encoder_x(im1)
        feats_t1_y = self.encoder_y(im1)
        feats_t2_x = self.encoder_x(im2)
        feats_t2_y = self.encoder_y(im2)

        # MFB para cada instante temporal
        fused_t1 = self.mfb(feats_t1_x, feats_t1_y)
        fused_t2 = self.mfb(feats_t2_x, feats_t2_y)

        # MSD para cada instante
        f0_t1, f1_t1 = self.msd_t1(fused_t1)
        f0_t2, f1_t2 = self.msd_t2(fused_t2)

        # LSS Predictor
        seg_t1 = self.lss_t1(f0_t1, size)
        seg_t2 = self.lss_t2(f0_t2, size)

        # SDM + SCD Predictor
        f_cd = self.sdm(f0_t1, f1_t1, fused_t1, f0_t2, f1_t2, fused_t2, size)
        binary_logits = self.scd_predictor(f_cd)

        return {
            "seg_t1": seg_t1,
            "seg_t2": seg_t2,
            "binary_change": binary_logits,
        }

    def forward(self, **kwargs) -> dict:
        if self.mode == "pretrain":
            return self._forward_pretrain(kwargs["sar"], kwargs["rgb"])
        else:
            return self._forward_finetune(kwargs["im1"], kwargs["im2"])

    # ── Transición pretrain → finetune ───────────────────────────────────────

    def switch_to_finetune(self):
        """
        Transiciona el modelo de modo 'pretrain' a 'finetune'.

        Pasos:
            1. Reemplazar encoder_x (SAR → RGB, mismo num canales que encoder_y)
               manteniendo pesos ImageNet para aprovechar los features visuales.
            2. Reemplazar cabezas LSS con el num_classes correcto para SECOND.
            3. Construir SDM y SCD Predictor (nuevos, se entrenan desde cero).
            4. Actualizar self.mode.

        Los pesos de encoder_y, MFB y MSD se conservan del preentrenamiento.
        """
        # 1. Adaptar encoder_x a imagen óptica (RGB, 3 canales)
        #    En finetune ambos encoders procesan imágenes ópticas.
        self.encoder_x = Encoder(in_channels=3, pretrained=True)

        # 2. Reemplazar cabezas LSS para num_classes_finetune (6 en SECOND)
        self.lss_t1 = LSSPredictor(in_ch=64, num_classes=self.num_classes_finetune)
        self.lss_t2 = LSSPredictor(in_ch=64, num_classes=self.num_classes_finetune)

        # 3. Construir módulos de cambio
        self._build_change_modules()

        # 4. Cambiar modo
        self.mode = "finetune"

        n_new = (
            sum(p.numel() for p in self.sdm.parameters())
            + sum(p.numel() for p in self.scd_predictor.parameters())
        ) / 1e6
        print(
            f"[MSCDNet] → modo 'finetune' activado. "
            f"Módulos nuevos (SDM + SCD): {n_new:.1f}M parámetros."
        )
