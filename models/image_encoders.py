"""Vision backbones for segmentation (UNI, CONCH, Phikon, MedCLIP, ResNet50)."""

from __future__ import annotations

import io
import os
import zipfile
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Sequence, Tuple
from urllib.request import urlretrieve

import conch.open_clip_custom as open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from transformers import AutoModel

from utils.hf_auth import configure_hf_token

SUPPORTED_BACKBONES = ("uni", "conch", "phikon", "medclip", "resnet50")

BACKBONE_SPECS: Dict[str, Dict[str, Any]] = {
    "uni": {
        "family": "timm_vit",
        "embed_dim": 1024,
        "depth": 24,
        "spatial_stride": 16,
        "supports_pyramid": True,
        "default_pyramid_layers": [6, 12, 18, 24],
        "default_low_level_layer": 6,
        "default_high_level_layer": 24,
    },
    "conch": {
        "family": "timm_vit",
        "embed_dim": 768,
        "depth": 12,
        "spatial_stride": 16,
        "supports_pyramid": True,
        "default_pyramid_layers": [3, 6, 9, 12],
        "default_low_level_layer": 3,
        "default_high_level_layer": 12,
    },
    "phikon": {
        "family": "hf_vit",
        "embed_dim": 768,
        "depth": 12,
        "spatial_stride": 16,
        "supports_pyramid": True,
        "default_pyramid_layers": [3, 6, 9, 12],
        "default_low_level_layer": 3,
        "default_high_level_layer": 12,
    },
    "medclip": {
        "family": "swin",
        "embed_dim": 768,
        "depth": 4,
        "spatial_stride": 16,
        "supports_pyramid": False,
        "stage_dims": (192, 384, 768, 768),
        "default_pyramid_layers": [2, 3, 4],
        "default_low_level_layer": 2,
        "default_high_level_layer": 4,
    },
    "resnet50": {
        "family": "cnn",
        "embed_dim": 2048,
        "depth": 4,
        "spatial_stride": 16,
        "supports_pyramid": False,
        "stage_dims": (256, 512, 1024, 2048),
        "default_pyramid_layers": [2, 3, 4],
        "default_low_level_layer": 3,
        "default_high_level_layer": 4,
    },
}

MEDCLIP_VIT_WEIGHTS_URL = (
    "https://storage.googleapis.com/pytrial/medclip-vit-pretrained.zip"
)


def normalize_backbone(name: str) -> str:
    key = str(name).lower().strip()
    if key not in BACKBONE_SPECS:
        raise ValueError(
            f"segmentation.backbone must be one of {SUPPORTED_BACKBONES}, got {name!r}"
        )
    return key


def backbone_spec(name: str) -> Dict[str, Any]:
    return BACKBONE_SPECS[normalize_backbone(name)]


def _validate_layer(idx: int, name: str, depth: int) -> int:
    if idx < 1 or idx > depth:
        raise ValueError(f"segmentation.{name} must be in [1, {depth}], got {idx}")
    return idx


def _to_timm_block_indices(layers: Sequence[int], depth: int) -> List[int]:
    return [_validate_layer(int(l), "layer", depth) - 1 for l in layers]


def _tokens_to_spatial(tokens: torch.Tensor, grid: int) -> torch.Tensor:
    """(B, N, D) patch tokens -> (B, D, grid, grid). Drops leading CLS if present."""
    b, n, d = tokens.shape
    n_patches = grid * grid
    if n == n_patches + 1:
        tokens = tokens[:, 1:, :]
    elif n != n_patches:
        tokens = tokens[:, -n_patches:, :]
    return tokens.permute(0, 2, 1).reshape(b, d, grid, grid)


def _spatial_to_tokens(spatial: torch.Tensor) -> torch.Tensor:
    b, c, h, w = spatial.shape
    return spatial.flatten(2).transpose(1, 2)


def _upsample_to_stride(spatial: torch.Tensor, target_stride: int, input_size: int) -> torch.Tensor:
    target = input_size // target_stride
    if spatial.shape[2] == target and spatial.shape[3] == target:
        return spatial
    return F.interpolate(spatial, size=(target, target), mode="bilinear", align_corners=False)


class BaseImageEncoder(nn.Module, ABC):
    family: str
    embed_dim: int
    depth: int
    spatial_stride: int
    supports_pyramid: bool

    @abstractmethod
    def forward_last_spatial(self, x: torch.Tensor) -> torch.Tensor:
        """Return (B, embed_dim, H/stride, W/stride) with ``stride == spatial_stride``."""

    @abstractmethod
    def forward_layer_spatial(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        """Return one block/stage map at ``spatial_stride`` resolution."""

    def forward_pyramid_spatials(
        self, x: torch.Tensor, layers: Sequence[int]
    ) -> List[torch.Tensor]:
        raise NotImplementedError(f"{type(self).__name__} does not support pyramid features")

    def forward_last_tokens(self, x: torch.Tensor) -> torch.Tensor:
        return _spatial_to_tokens(self.forward_last_spatial(x))

    def forward_layer_tokens(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        return _spatial_to_tokens(self.forward_layer_spatial(x, layer))


class TimmViTEncoder(BaseImageEncoder):
    def __init__(self, model: nn.Module, depth: int, embed_dim: int, spatial_stride: int = 16):
        super().__init__()
        self.model = model
        self.depth = depth
        self.embed_dim = embed_dim
        self.spatial_stride = spatial_stride
        self.family = "timm_vit"
        self.supports_pyramid = True

    def _grid(self, x: torch.Tensor) -> int:
        return x.shape[2] // self.spatial_stride

    def forward_last_spatial(self, x: torch.Tensor) -> torch.Tensor:
        grid = self._grid(x)
        feats = self.model.forward_features(x)
        return _tokens_to_spatial(feats, grid)

    def forward_layer_spatial(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        grid = self._grid(x)
        idx = _validate_layer(layer, "layer", self.depth) - 1
        if layer >= self.depth:
            return self.forward_last_spatial(x)
        inter = self.model.get_intermediate_layers(x, [idx], reshape=False)
        return _tokens_to_spatial(inter[0], grid)

    def forward_pyramid_spatials(
        self, x: torch.Tensor, layers: Sequence[int]
    ) -> List[torch.Tensor]:
        grid = self._grid(x)
        indices = _to_timm_block_indices(layers, self.depth)
        inter = self.model.get_intermediate_layers(x, indices, reshape=False)
        return [_tokens_to_spatial(f, grid) for f in inter]


class HFViTEncoder(BaseImageEncoder):
    def __init__(self, model: nn.Module, depth: int, embed_dim: int, spatial_stride: int = 16):
        super().__init__()
        self.model = model
        self.depth = depth
        self.embed_dim = embed_dim
        self.spatial_stride = spatial_stride
        self.family = "hf_vit"
        self.supports_pyramid = True

    def _grid(self, x: torch.Tensor) -> int:
        return x.shape[2] // self.spatial_stride

    def _hidden(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        idx = _validate_layer(layer, "layer", self.depth)
        out = self.model(
            pixel_values=x,
            interpolate_pos_encoding=True,
            output_hidden_states=True,
        )
        # hidden_states[0] = embeddings; block k -> index k
        return out.hidden_states[idx]

    def forward_last_spatial(self, x: torch.Tensor) -> torch.Tensor:
        grid = self._grid(x)
        tokens = self._hidden(x, self.depth)
        return _tokens_to_spatial(tokens, grid)

    def forward_layer_spatial(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        grid = self._grid(x)
        tokens = self._hidden(x, layer)
        return _tokens_to_spatial(tokens, grid)

    def forward_pyramid_spatials(
        self, x: torch.Tensor, layers: Sequence[int]
    ) -> List[torch.Tensor]:
        grid = self._grid(x)
        out = self.model(
            pixel_values=x,
            interpolate_pos_encoding=True,
            output_hidden_states=True,
        )
        maps: List[torch.Tensor] = []
        for layer in layers:
            idx = _validate_layer(int(layer), "pyramid_layers", self.depth)
            maps.append(_tokens_to_spatial(out.hidden_states[idx], grid))
        return maps


class StageProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, out_dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class ResNetEncoder(BaseImageEncoder):
    def __init__(self, model: nn.Module, stage_dims: Sequence[int], embed_dim: int):
        super().__init__()
        self.model = model
        self.stage_dims = tuple(int(d) for d in stage_dims)
        self.depth = len(self.stage_dims)
        self.embed_dim = embed_dim
        self.spatial_stride = 16
        self.family = "cnn"
        self.supports_pyramid = False
        self.stage_projs = nn.ModuleList(
            [StageProjector(d, embed_dim) for d in self.stage_dims]
        )

    def _stage_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        return list(self.model(x))

    def _project_stage(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        idx = _validate_layer(layer, "layer", self.depth) - 1
        spatial = self._stage_maps(x)[idx]
        spatial = self.stage_projs[idx](spatial)
        return _upsample_to_stride(spatial, self.spatial_stride, x.shape[2])

    def forward_last_spatial(self, x: torch.Tensor) -> torch.Tensor:
        return self._project_stage(x, self.depth)

    def forward_layer_spatial(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        return self._project_stage(x, layer)


class SwinMedCLIPEncoder(BaseImageEncoder):
    def __init__(self, model: nn.Module, stage_dims: Sequence[int], embed_dim: int):
        super().__init__()
        self.model = model
        self.stage_dims = tuple(int(d) for d in stage_dims)
        self.depth = len(self.stage_dims)
        self.embed_dim = embed_dim
        self.spatial_stride = 16
        self.family = "swin"
        self.supports_pyramid = False
        self.stage_projs = nn.ModuleList(
            [StageProjector(d, embed_dim) for d in self.stage_dims]
        )

    def _stage_tokens(self, x: torch.Tensor) -> List[torch.Tensor]:
        out = self.model(pixel_values=x, output_hidden_states=True)
        # hidden_states[1..depth] are stage outputs (skip patch-embed sequence)
        return list(out.hidden_states[1 : self.depth + 1])

    def _tokens_to_spatial_auto(self, tokens: torch.Tensor) -> torch.Tensor:
        b, n, d = tokens.shape
        side = int(n**0.5)
        if side * side != n:
            raise RuntimeError(f"MedCLIP stage token count {n} is not square")
        return tokens.permute(0, 2, 1).reshape(b, d, side, side)

    def _project_stage(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        idx = _validate_layer(layer, "layer", self.depth) - 1
        tokens = self._stage_tokens(x)[idx]
        spatial = self._tokens_to_spatial_auto(tokens)
        spatial = self.stage_projs[idx](spatial)
        return _upsample_to_stride(spatial, self.spatial_stride, x.shape[2])

    def forward_last_spatial(self, x: torch.Tensor) -> torch.Tensor:
        return self._project_stage(x, self.depth)

    def forward_layer_spatial(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        return self._project_stage(x, layer)


def _load_medclip_swin_weights(vision_model: nn.Module) -> None:
    cache = os.path.join(
        os.path.expanduser("~"),
        ".cache",
        "medclip",
        "medclip-vit-pretrained.zip",
    )
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    if not os.path.isfile(cache):
        urlretrieve(MEDCLIP_VIT_WEIGHTS_URL, cache)
    with zipfile.ZipFile(cache) as zf:
        with zf.open("pytorch_model.bin") as fh:
            state = torch.load(fh, map_location="cpu", weights_only=False)
    vision_sd = {
        k.replace("vision_model.", ""): v
        for k, v in state.items()
        if k.startswith("vision_model.")
    }
    vision_model.load_state_dict(vision_sd, strict=True)


def build_image_encoder(backbone: str, cfg: Dict[str, Any]) -> BaseImageEncoder:
    configure_hf_token(cfg)
    name = normalize_backbone(backbone)
    spec = backbone_spec(name)

    if name == "uni":
        model = timm.create_model(
            "hf-hub:MahmoodLab/uni",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
            num_classes=0,
        )
        return TimmViTEncoder(
            model,
            depth=spec["depth"],
            embed_dim=spec["embed_dim"],
            spatial_stride=spec["spatial_stride"],
        )

    if name == "conch":
        clip_model, _ = open_clip.create_model_from_pretrained(
            "conch_ViT-B-16",
            checkpoint_path="hf_hub:MahmoodLab/conch",
        )
        trunk = clip_model.visual.trunk
        return TimmViTEncoder(
            trunk,
            depth=spec["depth"],
            embed_dim=spec["embed_dim"],
            spatial_stride=spec["spatial_stride"],
        )

    if name == "phikon":
        model = AutoModel.from_pretrained("owkin/phikon", trust_remote_code=True)
        return HFViTEncoder(
            model,
            depth=spec["depth"],
            embed_dim=spec["embed_dim"],
            spatial_stride=spec["spatial_stride"],
        )

    if name == "medclip":
        from medclip import MedCLIPVisionModelViT

        wrapper = MedCLIPVisionModelViT()
        _load_medclip_swin_weights(wrapper)
        return SwinMedCLIPEncoder(
            wrapper.model,
            stage_dims=spec["stage_dims"],
            embed_dim=spec["embed_dim"],
        )

    if name == "resnet50":
        model = timm.create_model(
            "resnet50",
            pretrained=True,
            features_only=True,
            out_indices=(1, 2, 3, 4),
        )
        return ResNetEncoder(
            model,
            stage_dims=spec["stage_dims"],
            embed_dim=spec["embed_dim"],
        )

    raise ValueError(f"Unsupported backbone {name!r}")
