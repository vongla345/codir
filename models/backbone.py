import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import conch.open_clip_custom as open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer as HFTokenizer

from models.deeplab_decoder import DeepLabV3Decoder, DeepLabV3PlusDecoder
from models.image_encoders import (
    BACKBONE_SPECS,
    backbone_spec,
    build_image_encoder,
    normalize_backbone,
)
from utils.hf_auth import configure_hf_token


class CONCHTextEncoder(nn.Module):
    """Frozen CONCH text encoder. Caches class embeddings after first forward."""

    def __init__(
        self,
        device: torch.device,
        class_names: Sequence[str],
        prompt_template: str = "a histopathology image of {class_name}",
    ):
        super().__init__()
        self.device = device
        self.class_names = [str(name) for name in class_names]
        if not self.class_names:
            raise ValueError("class_names is empty.")
        if "{class_name}" not in prompt_template:
            raise ValueError("text.prompt_template must contain '{class_name}'.")
        self.prompt_template = str(prompt_template)

        model, _ = open_clip.create_model_from_pretrained(
            "conch_ViT-B-16",
            checkpoint_path="hf_hub:MahmoodLab/conch",
        )
        self.model = model.to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self._tokenizer_path = os.path.join(
            os.path.dirname(open_clip.__file__),
            "tokenizers",
            "conch_byte_level_bpe_uncased.json",
        )
        self._cache: Optional[torch.Tensor] = None
        self._tok: Optional[HFTokenizer] = None

    def _tokenizer(self) -> HFTokenizer:
        if self._tok is None:
            self._tok = HFTokenizer.from_file(self._tokenizer_path)
        return self._tok

    @torch.no_grad()
    def _encode(self) -> torch.Tensor:
        """Returns cached class embeddings with shape (n_cls, D)."""
        tok = self._tokenizer()
        pad_id = tok.token_to_id("<pad>")
        ids_list = []
        prompts = [
            self.prompt_template.format(class_name=class_name)
            for class_name in self.class_names
        ]
        for p in prompts:
            enc = tok.encode(p)
            ids = enc.ids[:127]
            ids += [pad_id] * (127 - len(ids))
            ids += [pad_id]
            ids_list.append(ids)
        tokens = torch.tensor(ids_list, dtype=torch.long).to(self.device)
        emb = self.model.encode_text(tokens)
        return F.normalize(emb, dim=-1)

    @property
    def num_text_classes(self) -> int:
        return len(self.class_names)

    def forward(self, batch_size: int) -> torch.Tensor:
        if self._cache is None:
            self._cache = self._encode()
        return self._cache.unsqueeze(0).expand(batch_size, -1, -1)


def build_conch_text_encoder(cfg: Dict[str, Any], device: torch.device) -> CONCHTextEncoder:
    configure_hf_token(cfg)
    text_cfg = cfg.get("text")
    if not isinstance(text_cfg, dict):
        raise ValueError("Config must define `text:` with `class_names`.")
    names = text_cfg.get("class_names")
    if not isinstance(names, (list, tuple)) or len(names) == 0:
        raise ValueError("Define non-empty `text.class_names`.")
    prompt_template = str(
        text_cfg.get("prompt_template", "a histopathology image of {class_name}")
    )

    return CONCHTextEncoder(
        device=device,
        class_names=[str(n) for n in names],
        prompt_template=prompt_template,
    )


class TextGuidedFusion(nn.Module):
    """Cross-attention: image patch tokens attend to CONCH text embeddings."""

    def __init__(self, img_dim: int, txt_dim: int = 512, heads: int = 4):
        super().__init__()
        self.proj_img = nn.Linear(img_dim, img_dim)
        self.proj_txt = nn.Linear(txt_dim, img_dim)
        self.proj_out = nn.Linear(img_dim, img_dim)
        self.attn = nn.MultiheadAttention(img_dim, heads, batch_first=True, dropout=0.1)
        self.norm = nn.LayerNorm(img_dim)

    def forward(self, img_feat: torch.Tensor, txt_emb: torch.Tensor) -> torch.Tensor:
        q = self.proj_img(img_feat)
        k = v = self.proj_txt(txt_emb)
        h, _ = self.attn(q, k, v)
        h = self.norm(q + h)
        return img_feat + self.proj_out(h)


def resolve_segmentation_build_options(seg: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize decoder / encoder-feature settings from YAML."""
    backbone = normalize_backbone(seg.get("backbone", "uni"))
    spec = backbone_spec(backbone)
    depth = int(spec["depth"])

    decoder = str(seg.get("decoder", "deeplabv3")).lower()
    if decoder not in ("deeplabv3", "deeplabv3plus"):
        raise ValueError(
            f"segmentation.decoder must be 'deeplabv3' or 'deeplabv3plus', got {decoder!r}"
        )

    use_pyramid_legacy = bool(seg.get("use_pyramid_feature", False))
    encoder_feature_mode = str(seg.get("encoder_feature_mode", "last")).lower()
    if use_pyramid_legacy:
        encoder_feature_mode = "pyramid"
    if encoder_feature_mode not in ("last", "pyramid"):
        raise ValueError(
            "segmentation.encoder_feature_mode must be 'last' or 'pyramid'"
        )
    if decoder == "deeplabv3plus" and encoder_feature_mode == "pyramid":
        encoder_feature_mode = "last"
    if encoder_feature_mode == "pyramid" and not spec.get("supports_pyramid", False):
        encoder_feature_mode = "last"

    pyramid_layers = seg.get("pyramid_layers", spec["default_pyramid_layers"])
    if not isinstance(pyramid_layers, (list, tuple)) or len(pyramid_layers) == 0:
        raise ValueError("segmentation.pyramid_layers must be a non-empty list")
    pyramid_layers = [int(x) for x in pyramid_layers]

    low_level_layer = int(seg.get("low_level_layer", spec["default_low_level_layer"]))
    high_level_layer = int(seg.get("high_level_layer", spec["default_high_level_layer"]))
    if not (1 <= low_level_layer <= depth):
        low_level_layer = int(spec["default_low_level_layer"])
    if not (1 <= high_level_layer <= depth):
        high_level_layer = int(spec["default_high_level_layer"])
    pyramid_layers = [
        int(x)
        for x in pyramid_layers
        if 1 <= int(x) <= depth
    ]
    if not pyramid_layers:
        pyramid_layers = list(spec["default_pyramid_layers"])

    return {
        "backbone": backbone,
        "decoder": decoder,
        "encoder_feature_mode": encoder_feature_mode,
        "pyramid_layers": pyramid_layers,
        "low_level_layer": low_level_layer,
        "high_level_layer": high_level_layer,
        "ms_scale": int(seg.get("ms_scale", 2)),
    }


class SegmentationModel(nn.Module):
    """Image encoder + optional TextGuidedFusion (CONCH) + DeepLabV3 / DeepLabV3+ decoder.

    ``decoder='deeplabv3'`` + ``encoder_feature_mode='last'``: final block tokens only.
    ``decoder='deeplabv3'`` + ``encoder_feature_mode='pyramid'``: fuse multi-layer tokens.
    ``decoder='deeplabv3plus'``: ASPP on a deep block + skip from a shallow block.
    """

    def __init__(
        self,
        encoder: nn.Module,
        backbone: str = "uni",
        txt_emb_dim: int = 512,
        freeze_enc: bool = True,
        aspp_cfg: Optional[Dict[str, Any]] = None,
        use_text_encoder: bool = True,
        decoder: str = "deeplabv3",
        encoder_feature_mode: str = "last",
        pyramid_layers: Optional[List[int]] = None,
        low_level_layer: int = 6,
        high_level_layer: int = 24,
        ms_scale: int = 2,
    ):
        super().__init__()
        self.backbone = normalize_backbone(backbone)
        self.use_text_encoder = use_text_encoder
        self.decoder_type = decoder
        self.encoder_feature_mode = encoder_feature_mode
        spec = backbone_spec(self.backbone)
        self.pyramid_layers = list(pyramid_layers or spec["default_pyramid_layers"])
        self.low_level_layer = low_level_layer
        self.high_level_layer = high_level_layer
        self.ms_scale = ms_scale

        self.encoder = encoder
        self.enc_dim = int(encoder.embed_dim)
        self.spatial_stride = int(encoder.spatial_stride)

        if decoder == "deeplabv3" and encoder_feature_mode == "pyramid":
            self.ms_reduce = nn.Conv2d(
                self.enc_dim * len(self.pyramid_layers), self.enc_dim, kernel_size=1
            )
        else:
            self.ms_reduce = None

        if freeze_enc:
            self.freeze_encoder()

        if use_text_encoder:
            self.prompt_offset = nn.Parameter(torch.zeros(1, 1, txt_emb_dim))
            self.fusion = TextGuidedFusion(self.enc_dim, txt_emb_dim, heads=4)

        acfg = dict(aspp_cfg or {})
        aspp_out = int(acfg.get("aspp_out", 256))
        rates = acfg.get("rates", (6, 12, 18))
        dil_t = (int(rates[0]), int(rates[1]), int(rates[2]))
        low_level_out = int(acfg.get("low_level_out", 48))

        if decoder == "deeplabv3":
            self.decoder = DeepLabV3Decoder(
                in_dim=self.enc_dim,
                aspp_out=aspp_out,
                rates=dil_t,
            )
        elif decoder == "deeplabv3plus":
            self.decoder = DeepLabV3PlusDecoder(
                in_dim=self.enc_dim,
                aspp_out=aspp_out,
                low_level_out=low_level_out,
                rates=dil_t,
            )
        else:
            raise ValueError(f"Unknown decoder {decoder!r}")

    def freeze_encoder(self):
        for name, p in self.encoder.named_parameters():
            if name.startswith("stage_projs"):
                p.requires_grad = True
            else:
                p.requires_grad = False

    def unfreeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = True

    def _encode_pyramid_spatial(self, x: torch.Tensor) -> torch.Tensor:
        target = x.shape[2] // self.spatial_stride * self.ms_scale
        maps = self.encoder.forward_pyramid_spatials(x, self.pyramid_layers)
        ms_feats = []
        for sp in maps:
            sp = F.interpolate(sp, size=(target, target), mode="bilinear", align_corners=False)
            ms_feats.append(sp)
        return self.ms_reduce(torch.cat(ms_feats, dim=1))

    def _encode_deeplabv3plus(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        low_spatial = self.encoder.forward_layer_spatial(x, self.low_level_layer)
        high_spatial = self.encoder.forward_layer_spatial(x, self.high_level_layer)
        return low_spatial, high_spatial

    def forward(self, x: torch.Tensor, txt_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = x.shape
        low_spatial = None
        high_spatial = None

        if self.decoder_type == "deeplabv3plus":
            low_spatial, high_spatial = self._encode_deeplabv3plus(x)
        elif self.encoder_feature_mode == "pyramid":
            high_spatial = self._encode_pyramid_spatial(x)
        else:
            high_spatial = self.encoder.forward_last_spatial(x)

        tokens = high_spatial.flatten(2).transpose(1, 2)

        if self.use_text_encoder and txt_emb is not None:
            txt_emb = txt_emb + self.prompt_offset
            fused_tokens = self.fusion(tokens, txt_emb)
            high_spatial = fused_tokens.permute(0, 2, 1).reshape(
                b, self.enc_dim, high_spatial.shape[2], high_spatial.shape[3]
            )

        if self.decoder_type == "deeplabv3plus":
            logits = self.decoder(high_spatial, low_spatial)
        else:
            logits = self.decoder(high_spatial)

        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        return logits, tokens


def build_segmentation_model(
    cfg: Dict[str, Any],
    freeze_enc: bool,
    grad_checkpointing: bool = False,
) -> SegmentationModel:
    configure_hf_token(cfg)
    seg = cfg.get("segmentation") or {}
    if grad_checkpointing:
        pass
    aspp_cfg = seg.get("aspp")
    if not isinstance(aspp_cfg, dict):
        aspp_cfg = {}
    text_cfg = cfg.get("text") or {}
    use_text_encoder = bool(text_cfg.get("use_text_encoder", True))
    build_opts = resolve_segmentation_build_options(seg)
    backbone = build_opts["backbone"]
    encoder = build_image_encoder(backbone, cfg)
    return SegmentationModel(
        encoder=encoder,
        backbone=backbone,
        freeze_enc=freeze_enc,
        aspp_cfg=aspp_cfg,
        use_text_encoder=use_text_encoder,
        decoder=build_opts["decoder"],
        encoder_feature_mode=build_opts["encoder_feature_mode"],
        pyramid_layers=build_opts["pyramid_layers"],
        low_level_layer=build_opts["low_level_layer"],
        high_level_layer=build_opts["high_level_layer"],
        ms_scale=build_opts["ms_scale"],
    )
