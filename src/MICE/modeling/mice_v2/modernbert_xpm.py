"""
Experimaestro-IR integration for ModernBERT MICE V2 architecture.
"""

import atexit
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from datamaestro_ir.data.base import IDTextRecord
from experimaestro import (
    Config,
    Constant,
    LightweightTask,
    Meta,
    Param,
    deprecate,
    field,
)
from transformers import AutoConfig, AutoModelForSequenceClassification
from xpm_torch.learner import (
    Learner,
    LearnerListener,
    LearnerListenerStatus,
    TrainState,
)
from xpm_torch.module import ModuleLoader, ReadmeSection, SimpleModuleLoader
from xpm_torch.trainers import TrainerContext
from xpm_torch.utils import to_device
from xpm_torch.utils.fabric import fallback_fa2_if_incompatible_precision
from xpmir.letor.records import BaseItems
from xpmir.rankers.scorer import AbstractModuleScorer
from xpmir.text.encoders import (
    EncoderOutput,
    TextEncoderBase,
    TokensEncoderOutput,
    TokensRepresentationOutput,
)
from xpmir.text.tokenizers import TokenizedTexts, TokenizerOptions

from training_utils import get_rank, is_rank_zero
from MICE.modeling.mice import MICEQueryDocTokenizer, MICETokenizedTexts, QueryDocInput
from MICE.modeling.mice_v2.compress_init import initialize_compressed_top_layers
from MICE.modeling.mice_v2.modernbert_hf import (
    BaseSAEDocumentBottleneck,
    BinaryTopKSAEDocumentBottleneck,
    ModernBertMiceConfig,
    ModernBertMiceForSequenceClassification,
    NativeSparseSAEDecoder,
    SparseTopKSAEDocumentBottleneck,
    SparsifyTritonSAEDecoder,
)
from .sae_xpm import (
    BinarySAERegularizer,
    BinarySAEStepHook,
)
from .scheduling import (
    compute_cosine_schedule,
    compute_exponential_schedule,
    compute_linear_schedule,
    compute_temperature_schedule,
    update_utility_temperature,
)
from .utility_xpm import (
    GatedValueRegularizer as _GatedValueRegularizer,
    UtilityRegularizer as _UtilityRegularizer,
    compute_model_norm_metrics,
    compute_token_split_metrics,
)


@deprecate
class UtilityRegularizer(_UtilityRegularizer):
    """Deprecated: moved to MICE.modeling.mice_v2.utility_xpm."""

    pass


@deprecate
class GatedValueRegularizer(_GatedValueRegularizer):
    """Deprecated: moved to MICE.modeling.mice_v2.utility_xpm."""

    pass


logger = logging.getLogger(__name__)

__all__ = [
    # Re-exported distributed utilities
    "is_rank_zero",
    "get_rank",
    # Re-exported scheduling utilities
    "compute_linear_schedule",
    "compute_cosine_schedule",
    "compute_exponential_schedule",
    "compute_temperature_schedule",
    "update_utility_temperature",
    # Re-exported utility regularization hooks & metrics
    "compute_model_norm_metrics",
    "compute_token_split_metrics",
    "UtilityRegularizer",
    "GatedValueRegularizer",
    "BinarySAERegularizer",
    "BinarySAEStepHook",
    # MICE V2 tasks and models
    "SaeConfig",
    "InitMICEV2ModernBERTFromHFID",
    "is_slideon_checkpoint",
    "InitMiceFromSlideOn",
    "find_latest_epoch_dir",
    "InitMICEV2FromCheckpoint",
    "InitMiceWithSAE",
    "EvalSparsityAccumulator",
    "InitEvalSparsityHook",
    "ValidationSparsityListener",
    "ModernBertMiceScorer",
    "MiceV2DocumentEncoder",
    "MiceV2QueryEncoder",
    "mice_v2_scorer",
]


class InitMICEV2ModernBERTFromHFID(LightweightTask):
    """Task to initialize weights of ModernBertMiceForSequenceClassification from HF checkpoint"""

    scorer: Param["ModernBertMiceScorer"]
    freeze_bottom_layers: Param[bool] = field(default=False, ignore_default=True)
    """Whether to freeze the bottom contextualization layers and embeddings after initializing from backbone"""

    def execute(self):
        scorer = self.scorer
        logger.info(f"Building MICE from ModernBERT Encoder {scorer.hf_id}")
        scorer.initialize()
        full_backbone = AutoModelForSequenceClassification.from_pretrained(scorer.hf_id)

        # 1. Embeddings
        if hasattr(full_backbone.model, "embeddings"):
            logger.info("Seeding embeddings from backbone")
            scorer.hf_model.model.embeddings.load_state_dict(
                full_backbone.model.embeddings.state_dict()
            )

        # 2. Bottom contextualization layers
        if hasattr(full_backbone.model, "layers"):
            logger.info(
                f"Seeding {scorer.n_contextualization_layers} bottom layers from backbone"
            )
            for i in range(scorer.n_contextualization_layers):
                if i < len(full_backbone.model.layers):
                    scorer.hf_model.model.layers[i].load_state_dict(
                        full_backbone.model.layers[i].state_dict()
                    )

        # 3. Top interaction layers
        compress_dim = getattr(scorer.hf_model.config, "compress_dim", 1.0)
        # `mice_v2_scorer()` already resolves "seed"'s compress_dim-dependent fallback
        # (seed from the pretrained checkpoint at compress_dim == 1.0, else "random")
        # before building this scorer, so scorer.compress_init_option is always one of
        # "seed" (compress_dim == 1.0 only), "random", "random_projection", or
        # "svd_projection" by the time it gets here -- no further resolution needed.
        compress_init_option = scorer.compress_init_option

        if compress_init_option == "random":
            logger.info(
                "compress_init_option='random': leaving top interaction layers at "
                "their own default (unseeded) initialization."
            )
        elif compress_init_option == "seed":
            if hasattr(full_backbone.model, "layers"):
                logger.info(
                    f"Seeding {len(scorer.hf_model.top_layers)} top layers from backbone"
                )
                for idx, top_layer in enumerate(scorer.hf_model.top_layers):
                    src_layer_idx = scorer.n_contextualization_layers + idx
                    if src_layer_idx < len(full_backbone.model.layers):
                        src_layer = full_backbone.model.layers[src_layer_idx]
                        norm_to_copy = (
                            src_layer.attn_norm
                            if hasattr(src_layer, "attn_norm")
                            and isinstance(src_layer.attn_norm, nn.LayerNorm)
                            else (
                                src_layer.mlp_norm
                                if hasattr(src_layer, "mlp_norm")
                                and isinstance(src_layer.mlp_norm, nn.LayerNorm)
                                else None
                            )
                        )
                        # 1. Unconditionally seed self-attention and MLP modules
                        if norm_to_copy is not None:
                            top_layer.self_attn_norm.load_state_dict(
                                norm_to_copy.state_dict()
                            )
                        if hasattr(src_layer, "mlp_norm") and isinstance(
                            src_layer.mlp_norm, nn.LayerNorm
                        ):
                            top_layer.mlp_norm.load_state_dict(
                                src_layer.mlp_norm.state_dict()
                            )

                        top_layer.self_attn.load_state_dict(src_layer.attn.state_dict())
                        top_layer.mlp.load_state_dict(src_layer.mlp.state_dict())

                        # 2. Conditionally seed cross-attention modules if enabled
                        if top_layer.cross_attn is not None:
                            if norm_to_copy is not None:
                                top_layer.cross_attn_norm.load_state_dict(
                                    norm_to_copy.state_dict()
                                )
                                if isinstance(
                                    top_layer.doc_cross_attn_norm, nn.LayerNorm
                                ):
                                    top_layer.doc_cross_attn_norm.load_state_dict(
                                        norm_to_copy.state_dict()
                                    )

                            top_layer.cross_attn.Wqkv.load_state_dict(
                                src_layer.attn.Wqkv.state_dict()
                            )
                            top_layer.cross_attn.Wo.load_state_dict(
                                src_layer.attn.Wo.state_dict()
                            )
        else:
            logger.info(
                f"Projection-derived init (compress_dim={compress_dim}): "
                f"initializing {len(scorer.hf_model.top_layers)} top layers via "
                f"compress_init_option={compress_init_option!r}"
            )
            initialize_compressed_top_layers(
                scorer.hf_model,
                full_backbone,
                scorer.n_contextualization_layers,
                compress_init_option,
            )

        # 4. Rotary embeddings
        logger.info("Seeding rotary_emb from backbone")
        scorer.hf_model.model.rotary_emb.load_state_dict(
            full_backbone.model.rotary_emb.state_dict()
        )

        # 5. Final LayerNorm
        if getattr(scorer.hf_model.config, "bottom_final_norm", True):
            logger.info("Seeding bottom final_norm from backbone")
            scorer.hf_model.model.final_norm.load_state_dict(
                full_backbone.model.final_norm.state_dict()
            )

        # 6. Classifier / Head
        if hasattr(full_backbone, "head"):
            logger.info("Seeding head from backbone")
            if hasattr(scorer.hf_model, "head"):
                scorer.hf_model.head.load_state_dict(full_backbone.head.state_dict())
            elif hasattr(scorer.hf_model, "classifier") and hasattr(
                full_backbone.head, "dense"
            ):
                # Copy head dense weight if classifier layer matches
                pass

        if self.freeze_bottom_layers:
            scorer.freeze_bottom_layers()

        logger.info("Successfully initialized ModernBertMiceScorer weights.")


def find_latest_epoch_dir(ckpt_path: Path) -> Optional[Path]:
    """Finds the latest epoch checkpoint directory (e.g. epoch-00000150) containing trainer.pth & optimizer.pth."""
    search_dirs = []
    checkpoints_dir = next(
        (p for p in [ckpt_path, *ckpt_path.parents] if p.name == "checkpoints"),
        None,
    )
    if checkpoints_dir is not None:
        search_dirs.append(checkpoints_dir)
    search_dirs.extend([ckpt_path, ckpt_path.parent])

    for d in search_dirs:
        if not d.exists():
            continue
        epoch_dirs = []
        for f in d.glob("epoch-*"):
            if f.is_dir():
                try:
                    epoch_num = int(f.name[len("epoch-") :])
                    epoch_dirs.append((epoch_num, f))
                except ValueError:
                    pass
        if epoch_dirs:
            epoch_dirs.sort(key=lambda x: x[0], reverse=True)
            for _, epoch_dir in epoch_dirs:
                if (epoch_dir / "trainer.pth").exists() and (
                    epoch_dir / "optimizer.pth"
                ).exists():
                    return epoch_dir
    return None


def is_slideon_checkpoint(source: Optional[str]) -> bool:
    """Check if source refers to a SlideOn SAE checkpoint."""
    if not source:
        return False
    source_str = str(source).lower()
    if "slideon" in source_str:
        return True
    try:
        from huggingface_hub import hf_hub_download
        from xpmir.text.huggingface.base import is_local_files_only
        import json

        source_p = Path(str(source)).expanduser()
        if source_p.is_file() and source_p.name == "config.json":
            cfg_path = str(source_p)
        elif source_p.is_dir() and (source_p / "config.json").is_file():
            cfg_path = str(source_p / "config.json")
        else:
            cfg_path = hf_hub_download(
                str(source), "config.json", local_files_only=is_local_files_only()
            )
        with open(cfg_path) as f:
            cfg = json.load(f)
            return cfg.get("model_type") == "slideon" or "head_config" in cfg
    except Exception:
        return False


class InitMiceFromSlideOn(LightweightTask):
    r"""Initializes ModernBertMiceScorer backbone and SAE bottleneck from SlideOn-SAE.

    SlideOn (`lightonai/SlideOn-SAE`) consists of a 22-layer ModernBERT backbone and a
    Top-32 Sparse Autoencoder (SAE) head trained on representations after the 22nd layer.

    This task initializes MICE V2 components as follows:
    1. **Embeddings**: `backbone.embeddings.*` -> `model.model.embeddings`
    2. **Bottom Contextualization Layers**: For $i \in [0, N_{ctx}-1]$, layers are loaded
       1-to-1 from `backbone.layers.{i}` (self-attention, MLP, and layer norms).
    3. **Top Interaction Layers**: For $idx \in [0, N_{inter}-1]$, if source layer index
       $src\_i = N_{ctx} + idx < 22$, self-attention, MLP, and layer norms are loaded from
       `backbone.layers.{src_i}`. Furthermore, cross-attention projection weights (`Wqkv`, `Wo`)
       and norms are seeded from `attn.Wqkv` and `attn.Wo`. If $src\_i \ge 22$ (e.g. when
       $N_{ctx}=22$), interaction layers remain at default initialization.
    4. **SAE Bottleneck**:
       - `head.W_enc` (shape $d \times M$) is transposed to $(M \times d)$ and loaded into `W_enc.weight`.
       - `head.b_enc` (shape $M$) is loaded into `W_enc.bias`.
       - `head.b_dec` (shape $d$) is shared between encoder pre-bias `b_pre` and decoder bias `b_dec`.
       - `head.W_dec` (shape $M \times d$) is loaded into `NativeSparseSAEDecoder.codebook.weight`
         or transposed to `W_dec_T` for `SparsifyTritonSAEDecoder`.
    5. **Freezing**:
       - `freeze_bottom_layers`: freezes embeddings and bottom contextualization layers.
       - `freeze_top_layers`: freezes top interaction layers and head.
       - `freeze_sae`: freezes SAE bottleneck parameters.
    """

    scorer: Param["ModernBertMiceScorer"]
    slideon_source: Param[str] = field(
        default="lightonai/SlideOn-SAE", ignore_default=True
    )
    freeze_bottom_layers: Param[bool] = field(default=False, ignore_default=True)
    freeze_top_layers: Param[bool] = field(default=False, ignore_default=True)
    freeze_sae: Param[bool] = field(default=False, ignore_default=True)
    freeze_utility: Param[bool] = field(default=False, ignore_default=True)

    def execute(self):
        from huggingface_hub import hf_hub_download
        from xpmir.text.huggingface.base import is_local_files_only
        import safetensors.torch

        scorer = self.scorer
        scorer.initialize()
        model = scorer.hf_model

        source_path = Path(self.slideon_source).expanduser()
        if source_path.is_file():
            weights_path = str(source_path)
        elif source_path.is_dir() and (source_path / "model.safetensors").is_file():
            weights_path = str(source_path / "model.safetensors")
        else:
            weights_path = hf_hub_download(
                self.slideon_source,
                "model.safetensors",
                local_files_only=is_local_files_only(),
            )

        logger.info(
            f"[InitMiceFromSlideOn] Loading SlideOn weights from {weights_path}"
        )
        with safetensors.torch.safe_open(weights_path, framework="pt") as f:
            all_keys = set(f.keys())

            # 1. Embeddings
            for key in ["tok_embeddings.weight", "norm.weight"]:
                backbone_key = f"backbone.embeddings.{key}"
                if backbone_key in all_keys:
                    model.model.embeddings.state_dict()[key].copy_(
                        f.get_tensor(backbone_key)
                    )

            # 2. Bottom contextualization layers
            n_ctx = model.config.n_contextualization_layers
            for i in range(n_ctx):
                layer = model.model.layers[i]
                for p_name, param in layer.named_parameters():
                    b_key = f"backbone.layers.{i}.{p_name}"
                    if b_key in all_keys:
                        param.data.copy_(f.get_tensor(b_key))

            # 3. Top interaction layers
            num_top = len(model.top_layers)
            for idx in range(num_top):
                src_i = n_ctx + idx
                top_layer = model.top_layers[idx]
                for p_name, param in top_layer.self_attn.named_parameters():
                    b_key = f"backbone.layers.{src_i}.attn.{p_name}"
                    if b_key in all_keys:
                        param.data.copy_(f.get_tensor(b_key))
                for p_name, param in top_layer.mlp.named_parameters():
                    b_key = f"backbone.layers.{src_i}.mlp.{p_name}"
                    if b_key in all_keys:
                        param.data.copy_(f.get_tensor(b_key))
                for p_name, param in top_layer.self_attn_norm.named_parameters():
                    b_key = f"backbone.layers.{src_i}.attn_norm.{p_name}"
                    if b_key in all_keys:
                        param.data.copy_(f.get_tensor(b_key))
                for p_name, param in top_layer.mlp_norm.named_parameters():
                    b_key = f"backbone.layers.{src_i}.mlp_norm.{p_name}"
                    if b_key in all_keys:
                        param.data.copy_(f.get_tensor(b_key))
                if top_layer.cross_attn is not None:
                    wqkv_key = f"backbone.layers.{src_i}.attn.Wqkv.weight"
                    if wqkv_key in all_keys:
                        top_layer.cross_attn.Wqkv.weight.data.copy_(
                            f.get_tensor(wqkv_key)
                        )
                    wo_key = f"backbone.layers.{src_i}.attn.Wo.weight"
                    if wo_key in all_keys:
                        top_layer.cross_attn.Wo.weight.data.copy_(f.get_tensor(wo_key))
                    if (
                        hasattr(top_layer, "cross_attn_norm")
                        and top_layer.cross_attn_norm is not None
                    ):
                        for (
                            p_name,
                            param,
                        ) in top_layer.cross_attn_norm.named_parameters():
                            b_key = f"backbone.layers.{src_i}.attn_norm.{p_name}"
                            if b_key in all_keys:
                                param.data.copy_(f.get_tensor(b_key))

            # 4. SAE Head weights -> bottleneck.compress & bottleneck.decompress
            if model.bottleneck is not None:
                if "head.W_enc" in all_keys:
                    w_enc = f.get_tensor("head.W_enc")  # (768, 32768)
                    model.bottleneck.compress.W_enc.weight.data.copy_(
                        w_enc.t().contiguous()
                    )
                if "head.b_enc" in all_keys:
                    b_enc = f.get_tensor("head.b_enc")  # (32768,)
                    model.bottleneck.compress.W_enc.bias.data.copy_(b_enc)
                if "head.b_dec" in all_keys:
                    b_dec = f.get_tensor("head.b_dec")  # (768,)
                    if getattr(model.bottleneck.compress, "b_pre", None) is not None:
                        model.bottleneck.compress.b_pre.data.copy_(b_dec)
                    if getattr(model.bottleneck.decompress, "b_dec", None) is not None:
                        model.bottleneck.decompress.b_dec.data.copy_(b_dec)
                w_dec = None
                if "head.W_dec" in all_keys:
                    w_dec = f.get_tensor("head.W_dec")  # (32768, 768)
                else:
                    sae_path = None
                    try:
                        cfg_path = Path(source_path) / "config.json"
                        if cfg_path.is_file():
                            with open(cfg_path) as cf:
                                sae_path = json.load(cf).get("sae_path")
                        else:
                            cfg_file = hf_hub_download(
                                self.slideon_source,
                                "config.json",
                                local_files_only=is_local_files_only(),
                            )
                            with open(cfg_file) as cf:
                                sae_path = json.load(cf).get("sae_path")
                    except Exception as e:
                        logger.debug(
                            f"[InitMiceFromSlideOn] Could not read sae_path from config: {e}"
                        )

                    if sae_path:
                        try:
                            logger.info(
                                f"[InitMiceFromSlideOn] Loading SAE decoder weights from sae_path '{sae_path}'"
                            )
                            sae_file = hf_hub_download(
                                sae_path,
                                "model.safetensors",
                                local_files_only=is_local_files_only(),
                            )
                            with safetensors.torch.safe_open(
                                sae_file, framework="pt"
                            ) as sae_f:
                                if "head.W_dec" in sae_f.keys():
                                    w_dec = sae_f.get_tensor("head.W_dec")
                        except Exception as e:
                            logger.warning(
                                f"[InitMiceFromSlideOn] Failed loading W_dec from sae_path '{sae_path}': {e}"
                            )

                    if w_dec is None and "head.W_enc" in all_keys:
                        logger.info(
                            "[InitMiceFromSlideOn] W_dec not found; using tied transpose of W_enc as decoder codebook."
                        )
                        w_dec = w_enc.t().contiguous()

                if w_dec is not None:
                    if hasattr(model.bottleneck.decompress, "codebook"):
                        model.bottleneck.decompress.codebook.weight.data.copy_(w_dec)
                    elif hasattr(model.bottleneck.decompress, "W_dec_T"):
                        model.bottleneck.decompress.W_dec_T.data.copy_(
                            w_dec.t().contiguous()
                        )

        # 5. Apply layer freezing flags
        if self.freeze_bottom_layers:
            scorer.freeze_bottom_layers()
        if self.freeze_top_layers:
            scorer.freeze_top_layers()
        if self.freeze_utility:
            scorer.freeze_utility()
        if self.freeze_sae and model.bottleneck is not None:
            for p in model.bottleneck.parameters():
                p.requires_grad = False


class InitMiceWithSAE(LightweightTask):
    """Initializes ModernBertMiceScorer with backbone from a pretrained MICE model
    and document bottleneck from a trained Top-k Sparse Autoencoder (TrainSAE)."""

    scorer: Param["ModernBertMiceScorer"]
    mice_source: Param[Union[ModuleLoader, str, Path]]
    sae_source: Param[Union[Config, str, Path]]

    freeze_bottom_layers: Param[bool] = field(default=True, ignore_default=True)
    freeze_sae: Param[bool] = field(default=True, ignore_default=True)
    freeze_sae_enc: Param[Optional[bool]] = field(default=None, ignore_default=True)
    freeze_top_layers: Param[bool] = field(default=False, ignore_default=True)
    freeze_utility: Param[bool] = field(default=False, ignore_default=True)

    def execute(self) -> None:
        import safetensors.torch
        from training_utils import resolve_trained_model_loader

        scorer = self.scorer

        # 1. Resolve and load pretrained MICE model weights BEFORE binding `model`
        if isinstance(self.mice_source, ModuleLoader):
            model_dir = Path(self.mice_source.path)
        elif isinstance(self.mice_source, (str, Path)):
            path_cand = Path(self.mice_source).expanduser()
            if path_cand.exists():
                model_dir = path_cand
            else:
                loader = resolve_trained_model_loader(str(self.mice_source))
                model_dir = Path(loader.path)
        else:
            raise TypeError(
                f"[InitMiceWithSAE] Unsupported mice_source type: {type(self.mice_source)}"
            )

        logger.info(
            f"[InitMiceWithSAE] Loading pretrained MICE weights from {model_dir}"
        )
        scorer.load_model(model_dir)
        model = scorer.hf_model

        # 2. Resolve SAE weights file and optional sibling config.json
        if hasattr(self.sae_source, "weights_path"):
            sae_path = Path(self.sae_source.weights_path)
        else:
            sae_path = Path(self.sae_source).expanduser()

        if sae_path.is_dir():
            candidates = [
                sae_path / "sae.safetensors",
                sae_path / "model.safetensors",
                sae_path / "final" / "sae.safetensors",
            ]
            found = False
            for cand in candidates:
                if cand.is_file():
                    sae_path = cand
                    found = True
                    break
            if not found:
                raise FileNotFoundError(
                    f"[InitMiceWithSAE] No sae.safetensors found in directory {sae_path}"
                )

        if not sae_path.is_file():
            raise FileNotFoundError(
                f"[InitMiceWithSAE] SAE weights file does not exist: {sae_path}"
            )

        sae_meta: Dict[str, object] = {}
        sae_meta_path = sae_path.parent / "config.json"
        if sae_meta_path.is_file():
            try:
                sae_meta = json.loads(sae_meta_path.read_text())
            except Exception as e:
                logger.warning(
                    f"[InitMiceWithSAE] Failed to read SAE metadata from {sae_meta_path}: {e}"
                )

        logger.info(
            f"[InitMiceWithSAE] Loading trained SAE weights into bottleneck from {sae_path}"
        )

        with safetensors.torch.safe_open(str(sae_path), framework="pt") as f:
            all_keys = set(f.keys())

            def get_t(name: str) -> Optional[torch.Tensor]:
                if f"head.{name}" in all_keys:
                    return f.get_tensor(f"head.{name}")
                if name in all_keys:
                    return f.get_tensor(name)
                return None

            sae_cfg = scorer.sae_config
            is_binary = bool(
                (sae_cfg is not None and sae_cfg.binary)
                or (model.config.doc_sae_binary is True)
                or bool(sae_meta.get("binary", False))
                or "head.log_tau" in all_keys
                or "log_tau" in all_keys
            )

            w_enc = get_t("W_enc")
            b_enc = get_t("b_enc")
            b_dec = get_t("b_dec")
            w_dec = get_t("W_dec")
            log_tau = get_t("log_tau")

            # Attach (or rebuild if binary mode mismatches) SAE document bottleneck
            needs_attach = model.bottleneck is None or (
                isinstance(model.bottleneck, BaseSAEDocumentBottleneck)
                and model.bottleneck.binary != is_binary
            )
            if needs_attach:
                d_in = model.config.hidden_size
                d_out = model.top_config.hidden_size

                features = sae_cfg.features if sae_cfg is not None else None
                if features is None and "features" in sae_meta:
                    features = int(sae_meta["features"])
                if features is None and w_dec is not None:
                    features = int(w_dec.shape[0])
                if features is None and b_enc is not None:
                    features = int(b_enc.shape[0])
                if features is None and w_enc is not None:
                    features = int(
                        w_enc.shape[1] if w_enc.shape[0] == d_in else w_enc.shape[0]
                    )
                if features is None:
                    raise ValueError(
                        "[InitMiceWithSAE] Cannot determine SAE `features` count to attach bottleneck. "
                        "Configure scorer.sae_config.features or provide a valid SAE checkpoint."
                    )

                k = sae_cfg.k if sae_cfg is not None else None
                if k is None and "k" in sae_meta:
                    k = int(sae_meta["k"])
                if k is None and model.config.doc_sae_k is not None:
                    k = int(model.config.doc_sae_k)
                if k is None:
                    raise ValueError(
                        "[InitMiceWithSAE] Cannot determine SAE top-`k` to attach bottleneck. "
                        "Configure scorer.sae_config.k or provide a sibling config.json with `k`."
                    )

                backend = (
                    sae_cfg.backend
                    if sae_cfg is not None
                    else model.config.doc_sae_backend
                )
                use_pre_bias = (
                    sae_cfg.use_pre_bias
                    if sae_cfg is not None
                    else model.config.doc_sae_use_pre_bias
                ) and not is_binary
                norm_recon = (
                    sae_cfg.normalize_reconstruction
                    if sae_cfg is not None
                    else (model.config.doc_sae_normalize_reconstruction is True)
                ) or is_binary

                if is_binary:
                    logger.info(
                        f"[InitMiceWithSAE] Attaching BinaryTopKSAEDocumentBottleneck "
                        f"(d_in={d_in}, d_out={d_out}, features={features}, k={k}, backend={backend!r})"
                    )
                    bottleneck: BaseSAEDocumentBottleneck = (
                        BinaryTopKSAEDocumentBottleneck(
                            in_features=d_in,
                            num_features=features,
                            k=k,
                            out_features=d_out,
                            backend=backend,
                            tau_init=getattr(model.config, "doc_sae_tau_init", 3.0),
                            tau_max=getattr(model.config, "doc_sae_tau_max", 5.0),
                        )
                    )
                else:
                    logger.info(
                        f"[InitMiceWithSAE] Attaching SparseTopKSAEDocumentBottleneck "
                        f"(d_in={d_in}, d_out={d_out}, features={features}, k={k}, "
                        f"backend={backend!r}, normalize_reconstruction={norm_recon})"
                    )
                    bottleneck = SparseTopKSAEDocumentBottleneck(
                        in_features=d_in,
                        num_features=features,
                        k=k,
                        out_features=d_out,
                        use_pre_bias=use_pre_bias,
                        backend=backend,
                        normalize_reconstruction=norm_recon,
                    )
                try:
                    ref_param = next(model.parameters())
                    bottleneck = bottleneck.to(
                        device=ref_param.device, dtype=ref_param.dtype
                    )
                except StopIteration:
                    pass

                model.bottleneck = bottleneck
                model.config.doc_sae_features = features
                model.config.doc_sae_k = k
                model.config.doc_sae_use_pre_bias = use_pre_bias
                model.config.doc_sae_backend = backend
                model.config.doc_sae_normalize_reconstruction = norm_recon
                model.config.doc_sae_binary = is_binary
                model.config.bottleneck_type = "sae"
            elif is_binary:
                model.config.doc_sae_use_pre_bias = False
                model.config.doc_sae_normalize_reconstruction = True
                model.config.doc_sae_binary = True
                model.config.bottleneck_type = "sae"

            if w_enc is None or w_dec is None:
                logger.warning(
                    f"[InitMiceWithSAE] SAE checkpoint {sae_path} is missing expected weight(s): "
                    f"W_enc={'present' if w_enc is not None else 'MISSING'}, "
                    f"W_dec={'present' if w_dec is not None else 'MISSING'} "
                    f"(available keys: {sorted(all_keys)})"
                )

            if w_enc is not None:
                target_shape = model.bottleneck.compress.W_enc.weight.shape
                if w_enc.shape == (target_shape[1], target_shape[0]) and (
                    target_shape[0] != target_shape[1] or "head.W_enc" in all_keys
                ):
                    w_enc_t = w_enc.t().contiguous()
                elif w_enc.shape == target_shape:
                    w_enc_t = w_enc.contiguous()
                else:
                    raise ValueError(
                        f"[InitMiceWithSAE] W_enc shape mismatch: got {tuple(w_enc.shape)}, "
                        f"expected {tuple(target_shape)} or {(target_shape[1], target_shape[0])}"
                    )
                if is_binary:
                    w_enc_t = F.normalize(w_enc_t.float(), p=2, dim=-1, eps=1e-8).to(
                        w_enc_t.dtype
                    )
                model.bottleneck.compress.W_enc.weight.data.copy_(w_enc_t)

            if b_enc is not None:
                model.bottleneck.compress.W_enc.bias.data.copy_(b_enc)

            if log_tau is not None and isinstance(
                model.bottleneck, BinaryTopKSAEDocumentBottleneck
            ):
                model.bottleneck.compress.log_tau.data.copy_(log_tau.reshape(()))
                logger.info(
                    "[InitMiceWithSAE] Loaded log_tau=%.4f (tau=%.4f) into BinaryTopKSAEEncoder.",
                    float(model.bottleneck.compress.log_tau.item()),
                    float(model.bottleneck.compress.log_tau.exp().item()),
                )

            if b_dec is not None:
                if is_binary:
                    logger.debug(
                        "[InitMiceWithSAE] Ignoring b_dec from checkpoint in binary SAE mode."
                    )
                else:
                    if model.bottleneck.compress.b_pre is not None:
                        model.bottleneck.compress.b_pre.data.copy_(b_dec)
                    if model.bottleneck.decompress.b_dec is not None:
                        model.bottleneck.decompress.b_dec.data.copy_(b_dec)

            if w_dec is not None:
                if isinstance(model.bottleneck.decompress, NativeSparseSAEDecoder):
                    model.bottleneck.decompress.codebook.weight.data.copy_(w_dec)
                elif isinstance(model.bottleneck.decompress, SparsifyTritonSAEDecoder):
                    model.bottleneck.decompress.W_dec_T.data.copy_(
                        w_dec.t().contiguous()
                    )
                else:
                    raise TypeError(
                        f"[InitMiceWithSAE] Unsupported SAE decoder type: "
                        f"{type(model.bottleneck.decompress)}"
                    )

        # 3. Apply freezing flags after bottleneck attachment
        if self.freeze_bottom_layers:
            scorer.freeze_bottom_layers()
        if self.freeze_top_layers:
            scorer.freeze_top_layers()
        if self.freeze_utility:
            scorer.freeze_utility()
        if self.freeze_sae and model.bottleneck is not None:
            for p in model.bottleneck.parameters():
                p.requires_grad = False
        elif is_binary and not self.freeze_sae and model.bottleneck is not None:
            freeze_enc = True if self.freeze_sae_enc is None else self.freeze_sae_enc
            if freeze_enc:
                for p in model.bottleneck.compress.parameters():
                    p.requires_grad = False
                logger.warning(
                    "[InitMiceWithSAE] Binary SAE with freeze_sae=False (freeze_sae_enc=%s): freezing encoder "
                    "`bottleneck.compress` and leaving only decoder `bottleneck.decompress` (W_dec) trainable.",
                    self.freeze_sae_enc,
                )
            else:
                logger.info(
                    "[InitMiceWithSAE] Binary SAE joint training enabled (freeze_sae=False, freeze_sae_enc=False): "
                    "encoder (`bottleneck.compress` with STE) and decoder (`bottleneck.decompress`) are both trainable."
                )

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_params = sum(
            p.numel() for p in model.parameters() if not p.requires_grad
        )
        total_params = trainable_params + frozen_params
        logger.info(
            f"[InitMiceWithSAE] Completed initialization (is_binary={is_binary}): "
            f"freeze_bottom={self.freeze_bottom_layers}, freeze_sae={self.freeze_sae}, "
            f"freeze_sae_enc={self.freeze_sae_enc}, "
            f"freeze_top={self.freeze_top_layers}, freeze_utility={self.freeze_utility} | "
            f"trainable={trainable_params:,} ({100.0 * trainable_params / max(total_params, 1):.2f}%), "
            f"frozen={frozen_params:,} ({100.0 * frozen_params / max(total_params, 1):.2f}%), "
            f"total={total_params:,}"
        )


class InitMICEV2FromCheckpoint(LightweightTask):
    """Initializes MICE V2 model from a trained Mice checkpoint path/loader, offers various other options e.g freezing bottom layers & utility predictor."""

    scorer: Param["ModernBertMiceScorer"]

    freeze_bottom_layers: Param[bool] = field(default=True, ignore_default=True)
    """Whether to freeze the bottom contextualization layers and embeddings after loading checkpoint"""

    checkpoint_loader: Param[ModuleLoader]
    """Path or ModuleLoader to the Phase 1 trained checkpoint (should contain model.safetensors or model/ directory)."""

    freeze_utility: Param[bool] = field(default=True, ignore_default=True)
    """Whether to freeze the utility predictor after loading checkpoint"""

    freeze_top_layers: Param[bool] = field(default=False, ignore_default=True)
    """Whether to freeze the top interaction layers and head after loading checkpoint (leaving bottleneck trainable)"""

    def execute(self):
        ckpt_path = Path(self.checkpoint_loader.path)
        logger.info("[InitMICEV2] Loading checkpoint from: %s", ckpt_path)

        latest_epoch_dir = find_latest_epoch_dir(ckpt_path)
        is_phase2_continuation = latest_epoch_dir is not None

        if (
            is_phase2_continuation
            and getattr(self.scorer, "compress_init_option", "seed") == "random"
        ):
            raise ValueError(
                "Cannot continue trainer checkpoint (epoch directory) with compress_init_option='random'. "
                "Either start a new training run from an exported model or use compress_init_option='seed'."
            )

        if is_phase2_continuation:
            # 1. Initialize scorer and freeze parameters on all ranks
            if not self.scorer._initialized:
                self.scorer.initialize()

            if self.freeze_utility:
                self.scorer.freeze_utility()

            if self.freeze_bottom_layers:
                self.scorer.freeze_bottom_layers()

            if self.freeze_top_layers:
                self.scorer.freeze_top_layers()

            # 2. Checkpoint copying only on rank zero for epoch directories
            if not is_rank_zero():
                logger.info(
                    "[InitMICEV2] Skipping checkpoint copying on non-zero rank (RANK=%s, LOCAL_RANK=%s)",
                    os.environ.get("RANK", "unknown"),
                    os.environ.get("LOCAL_RANK", "unknown"),
                )
                if (
                    torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                ):
                    torch.distributed.barrier()
                return
            else:
                logger.info(
                    "[InitMICEV2] Found full checkpoint from trainer path at: %s. "
                    "Copying full checkpoint (model weights, optimizer.pth, trainer.pth) to epoch-00000000.",
                    latest_epoch_dir,
                )

            # Read Phase 1 step count from info.json
            phase1_steps = 0
            if (latest_epoch_dir / "info.json").exists():
                try:
                    with (latest_epoch_dir / "info.json").open("rt") as fp:
                        p1_info = json.load(fp)
                        phase1_steps = p1_info.get("steps", 0)
                    logger.info(
                        "[InitMICEV2] Preserving Phase 1 step count (%d) for TensorBoard continuity at epoch 0",
                        phase1_steps,
                    )
                except Exception as e:
                    logger.warning(
                        "[InitMICEV2] Could not read steps from Phase 1 info.json: %s",
                        e,
                    )

            # Helper function to populate epoch-00000000 directory
            def copy_to_epoch_zero(target_base_dir: Path):
                epoch_zero = target_base_dir / "epoch-00000000"
                if epoch_zero.exists():
                    logging.warning(
                        "[InitMICEV2] Removing existing epoch-00000000 directory at %s",
                        epoch_zero,
                    )
                    shutil.rmtree(epoch_zero)

                shutil.copytree(latest_epoch_dir, epoch_zero)

                # Copy trainer & optimizer state dicts if present
                if (latest_epoch_dir / "trainer.pth").exists():
                    shutil.copy2(
                        latest_epoch_dir / "trainer.pth", epoch_zero / "trainer.pth"
                    )
                # Write info.json resetting epoch to 0 but preserving total steps
                with (epoch_zero / "info.json").open("wt") as fp:
                    json.dump({"epoch": 0, "steps": phase1_steps}, fp)

                logger.info("[InitMICEV2] Populated epoch-00000000 at %s", epoch_zero)

            # Populate process cwd checkpoints/epoch-00000000
            copy_to_epoch_zero(Path.cwd() / "checkpoints")

            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.barrier()
            return

        # latest_epoch_dir is None: exported model or HF Hub checkpoint
        model_dir = ckpt_path.parent if ckpt_path.is_file() else ckpt_path
        if (
            (model_dir / "model.safetensors").exists()
            or (model_dir / "pytorch_model.bin").exists()
            or (model_dir / "model").exists()
        ):
            target_compress_dim = getattr(self.scorer, "compress_dim", 1.0)
            target_compress_init = getattr(self.scorer, "compress_init_option", "seed")

            ckpt_compress_dim = 1.0
            cfg_path = model_dir / "config.json"
            if not cfg_path.exists() and (model_dir / "model" / "config.json").exists():
                cfg_path = model_dir / "model" / "config.json"
            if cfg_path.exists():
                try:
                    with cfg_path.open("rt") as f:
                        ckpt_cfg = json.load(f)
                        ckpt_compress_dim = ckpt_cfg.get("compress_dim", 1.0)
                except Exception as e:
                    logger.warning(
                        "[InitMICEV2] Failed to read config.json at %s: %s", cfg_path, e
                    )

            ignore_top = (
                target_compress_dim != ckpt_compress_dim
                or target_compress_init == "random"
            )

            logger.info(
                "[InitMICEV2] latest_epoch_dir is None: loading weights directly from exported model %s (ignore_top=%s)",
                model_dir,
                ignore_top,
            )
            self.scorer.load_model(model_dir, ignore_top=ignore_top)

            target_compress_dim = getattr(self.scorer, "compress_dim", 1.0)
            target_compress_init = getattr(self.scorer, "compress_init_option", "seed")
            current_compress_dim = getattr(
                self.scorer.hf_model.config, "compress_dim", 1.0
            )

            if (
                target_compress_dim != current_compress_dim
                or target_compress_init == "random"
            ):
                logger.info(
                    "[InitMICEV2] Calling build_top_layers: "
                    "compress_dim=%s (was %s), compress_init_option=%r",
                    target_compress_dim,
                    current_compress_dim,
                    target_compress_init,
                )
                self.scorer.build_top_layers(
                    compress_dim=target_compress_dim,
                    compress_init_option=target_compress_init,
                )

            if self.freeze_utility:
                self.scorer.freeze_utility()
            if self.freeze_bottom_layers:
                self.scorer.freeze_bottom_layers()
            if self.freeze_top_layers:
                self.scorer.freeze_top_layers()
        else:
            logger.info(
                "[InitMICEV2] latest_epoch_dir is None and no exported weights file found at %s. "
                "Skipping weight loading.",
                ckpt_path,
            )
            if not self.scorer._initialized:
                self.scorer.initialize()
            if self.freeze_utility:
                self.scorer.freeze_utility()
            if self.freeze_bottom_layers:
                self.scorer.freeze_bottom_layers()
            if self.freeze_top_layers:
                self.scorer.freeze_top_layers()

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()


class EvalSparsityAccumulator:
    """Accumulator for evaluation document token sparsity metrics across batches/ranks."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.total_tokens: int = 0
        self.pruned_tokens: int = 0
        self.sum_utilities: float = 0.0
        logger.info(
            f"[EvalSparsityAccumulator] Instantiated with threshold={self.threshold}"
        )

    def reset(self):
        logger.debug("[EvalSparsityAccumulator] Resetting token accumulators")
        self.total_tokens = 0
        self.pruned_tokens = 0
        self.sum_utilities = 0.0

    def update(self, utilities: torch.Tensor, doc_mask: Optional[torch.Tensor] = None):
        """Accumulate token counts and utilities for non-padding tokens."""
        if utilities is None or utilities.numel() == 0:
            return

        if (
            doc_mask is not None
            and utilities.ndim == 3
            and utilities.shape[:2] == doc_mask.shape[:2]
        ):
            mask = doc_mask.unsqueeze(-1).bool()
            valid_u = utilities.masked_select(mask)
        else:
            valid_u = utilities.view(-1)

        if valid_u.numel() == 0:
            return

        n_tokens = valid_u.numel()
        n_pruned = int((valid_u <= self.threshold).sum().item())
        sum_u = float(valid_u.sum().item())

        self.total_tokens += n_tokens
        self.pruned_tokens += n_pruned
        self.sum_utilities += sum_u

    def compute(self, fabric=None) -> Tuple[Dict[str, float], bool]:
        """Aggregate stats across Fabric ranks or torch.distributed (if multi-GPU) and return metrics.

        Returns:
            (stats, gather_succeeded): Tuple of metric dictionary and a boolean
            indicating whether multi-rank gathering succeeded.
        """
        total = self.total_tokens
        pruned = self.pruned_tokens
        sum_u = self.sum_utilities

        is_multi_rank = (
            fabric is not None and getattr(fabric, "world_size", 1) > 1
        ) or (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        )
        gather_succeeded = not is_multi_rank

        if is_multi_rank:
            try:
                if not (
                    torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                ):
                    raise RuntimeError(
                        "torch.distributed is uninitialized or already destroyed at exit"
                    )

                if fabric is not None and getattr(fabric, "world_size", 1) > 1:
                    t = torch.tensor(
                        [total, pruned, sum_u],
                        device=fabric.device,
                        dtype=torch.float64,
                    )
                    t = fabric.all_reduce(t, reduce_op="sum")
                    total = int(t[0].item())
                    pruned = int(t[1].item())
                    sum_u = float(t[2].item())
                    gather_succeeded = True
                    logger.info(
                        f"[EvalSparsityAccumulator] Fabric all-reduced stats: total={total}, pruned={pruned}, sum={sum_u:.4f}"
                    )
                elif (
                    torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                ):
                    t = torch.tensor(
                        [total, pruned, sum_u],
                        dtype=torch.float64,
                        device=torch.cuda.current_device(),
                    )
                    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
                    total = int(t[0].item())
                    pruned = int(t[1].item())
                    sum_u = float(t[2].item())
                    gather_succeeded = True
                    logger.info(
                        f"[EvalSparsityAccumulator] torch.distributed all-reduced stats: total={total}, pruned={pruned}, sum={sum_u:.4f}"
                    )
            except Exception as e:
                gather_succeeded = False
                logger.warning(
                    f"[EvalSparsityAccumulator] Multi-rank gather failed ({e}). "
                    f"Falling back to local rank metrics (total_tokens={total})."
                )

        denom = max(total, 1)
        stats = {
            "sparsity": pruned / denom,
            "mean_utility": sum_u / denom,
            "kept_ratio": (total - pruned) / denom,
            "total_tokens": total,
            "pruned_tokens": pruned,
            "sum_utilities": sum_u,
        }
        logger.info(
            f"[EvalSparsityAccumulator] Computed metrics (gather_succeeded={gather_succeeded}): {stats}"
        )
        return stats, gather_succeeded

    def flush_to_file(self, fabric=None, output_filename: str = "eval_sparsity.json"):
        """Flush computed metrics to JSON file.

        - Rank 0: Always writes output_filename (default: eval_sparsity.json).
        - Rank != 0: Only writes eval_sparsity_{rank}.json if multi-rank gather failed.
        """
        rank = get_rank(fabric=fabric)
        logger.info(
            f"[EvalSparsityAccumulator] Triggering flush_to_file at CWD={Path.cwd()} (rank={rank}, total_tokens={self.total_tokens})"
        )
        if self.total_tokens == 0:
            logger.warning(
                f"[EvalSparsityAccumulator] Rank {rank}: total_tokens is 0 during flush_to_file; skipping write."
            )
            return

        stats, gather_succeeded = self.compute(fabric=fabric)

        if rank == 0:
            out_path = Path.cwd() / output_filename
            try:
                with out_path.open("w") as fp:
                    json.dump(stats, fp, indent=2)
                logger.info(
                    f"[EvalSparsityAccumulator] (Rank 0) Successfully wrote evaluation sparsity metrics to {out_path}: {stats}"
                )
            except Exception as e:
                logger.error(
                    f"[EvalSparsityAccumulator] Failed to write {output_filename}: {e}"
                )
        elif not gather_succeeded:
            out_filename = f"eval_sparsity_{rank}.json"
            out_path = Path.cwd() / out_filename
            try:
                with out_path.open("w") as fp:
                    json.dump(stats, fp, indent=2)
                logger.warning(
                    f"[EvalSparsityAccumulator] (Rank {rank}) Wrote fallback per-rank sparsity metrics to {out_path}: {stats}"
                )
            except Exception as e:
                logger.error(
                    f"[EvalSparsityAccumulator] Failed to write {out_filename}: {e}"
                )


def _resolve_eval_sparsity_threshold(
    scorer: Any, explicit_threshold: Optional[float]
) -> float:
    """Resolve the eval sparsity threshold matching the model's ``eval()`` pruning cutoff.

    Delegates to ``hf_model.resolve_gating_policy(training=False)`` when initialized,
    and mirrors the Hard Concrete ``0.0 -> 0.5`` median-rounding rule on uninitialized
    scorer configs.
    """
    if explicit_threshold is not None and explicit_threshold > 0.0:
        return explicit_threshold

    hf_model = getattr(scorer, "hf_model", None)
    if isinstance(hf_model, ModernBertMiceForSequenceClassification):
        policy = hf_model.resolve_gating_policy(training=False)
        if explicit_threshold is None or (
            explicit_threshold == 0.0
            and hf_model.config.use_hard_concrete
            and hf_model.config.hard_pruning
        ):
            return policy.prune_threshold
        return explicit_threshold

    if explicit_threshold is not None:
        return explicit_threshold

    use_hc = bool(scorer.use_hard_concrete)
    hard_prune = use_hc if scorer.hard_pruning is None else bool(scorer.hard_pruning)
    thr = scorer.hard_prune_threshold
    if use_hc and hard_prune:
        return thr if thr > 0.0 else 0.5
    return thr


class InitEvalSparsityHook(LightweightTask):
    """Init task attached to evaluations that initializes EvalSparsityAccumulator on ModernBertMiceScorer and registers an atexit hook to flush eval_sparsity.json at evaluation process exit."""

    scorer: Param["ModernBertMiceScorer"]
    threshold: Param[Optional[float]] = field(default=None, ignore_default=True)

    def execute(self):
        logger.debug(
            f"[InitEvalSparsityHook] Lifecycle Step: Executing InitTask in CWD={Path.cwd()}"
        )
        scorer = self.scorer.module if hasattr(self.scorer, "module") else self.scorer

        effective_threshold = _resolve_eval_sparsity_threshold(scorer, self.threshold)
        logger.info(
            f"[InitEvalSparsityHook] Effective eval sparsity threshold resolved to: {effective_threshold}"
        )

        if (
            not hasattr(scorer, "eval_sparsity_tracker")
            or scorer.eval_sparsity_tracker is None
        ):
            logger.debug(
                f"[InitEvalSparsityHook] Attaching new EvalSparsityAccumulator(threshold={effective_threshold}) to scorer"
            )
            scorer.eval_sparsity_tracker = EvalSparsityAccumulator(
                threshold=effective_threshold
            )
        else:
            logger.debug(
                f"[InitEvalSparsityHook] Updating existing EvalSparsityAccumulator threshold to {effective_threshold}"
            )
            scorer.eval_sparsity_tracker.threshold = effective_threshold

        scorer.eval_sparsity_tracker.reset()

        def _atexit_flush():
            logger.info(
                "[InitEvalSparsityHook] Lifecycle Step: atexit handler triggered at process exit"
            )
            fabric = getattr(scorer, "fabric", None)
            if (
                hasattr(scorer, "eval_sparsity_tracker")
                and scorer.eval_sparsity_tracker is not None
            ):
                scorer.eval_sparsity_tracker.flush_to_file(fabric=fabric)
            else:
                logger.warning(
                    "[InitEvalSparsityHook] atexit handler found no eval_sparsity_tracker on scorer!"
                )

        atexit.register(_atexit_flush)
        logger.info(
            "[InitEvalSparsityHook] Lifecycle Step: Registered _atexit_flush handler"
        )


class ValidationSparsityListener(LearnerListener):
    """Monitors token sparsity and mean utility across all validations during training,
    using EvalSparsityAccumulator on ModernBertMiceScorer.
    """

    id: Meta[str] = field(default="validation_sparsity", overrides=True)
    threshold: Param[Optional[float]] = field(default=None, ignore_default=True)
    validation_interval: Param[int] = field(default=1, ignore_default=True)

    def initialize(self, learner: "Learner", context: TrainerContext):
        super().initialize(learner, context)
        model = getattr(learner, "model", None)
        scorer = getattr(model, "module", model) if model is not None else None
        if scorer is not None:
            effective_threshold = _resolve_eval_sparsity_threshold(
                scorer, self.threshold
            )
            scorer.eval_sparsity_tracker = EvalSparsityAccumulator(
                threshold=effective_threshold
            )
            scorer.eval_sparsity_tracker.reset()

    def __call__(self, state: TrainState) -> LearnerListenerStatus:
        if state.epoch % self.validation_interval != 0:
            return LearnerListenerStatus.NO_DECISION

        model = getattr(self.learner, "model", None)
        scorer = getattr(model, "module", model) if model is not None else None
        tracker = getattr(scorer, "eval_sparsity_tracker", None)
        if tracker is None or tracker.total_tokens == 0:
            return LearnerListenerStatus.NO_DECISION

        fabric = getattr(self.context, "fabric", None)
        stats, _ = tracker.compute(fabric=fabric)

        if self.context.is_global_zero():
            metrics_logger = getattr(self.context, "metrics_logger", None)
            step = getattr(state, "step", None)
            if step is None or callable(step):
                step = getattr(getattr(self.context, "state", None), "step", 0)
            if metrics_logger is not None:
                metrics_logger.log_scalar(
                    "validation/sparsity", stats["sparsity"], step
                )
                metrics_logger.log_scalar(
                    "validation/mean_utility", stats["mean_utility"], step
                )
                metrics_logger.flush()

            logger.info(
                f"[Validation Sparsity] Epoch {state.epoch} (step {step}): "
                f"sparsity={stats['sparsity']:.2%}, mean_utility={stats['mean_utility']:.4f} "
                f"({stats['pruned_tokens']:,}/{stats['total_tokens']:,} tokens pruned at threshold {tracker.threshold})"
            )

        tracker.reset()
        return LearnerListenerStatus.NO_DECISION


class SaeConfig(Config):
    """Configuration for document Sparse Autoencoder (SAE) bottleneck."""

    features: Param[Optional[int]] = field(default=None, ignore_default=True)
    """Number of dictionary features (M) for document Sparse Autoencoder bottleneck."""

    k: Param[Optional[int]] = field(default=None, ignore_default=True)
    """Top-k active features per document token in Sparse Autoencoder bottleneck."""

    use_pre_bias: Param[bool] = field(default=True, ignore_default=True)
    """Whether to use pre-centering bias in SAE encoder (tied with decoder bias)."""

    backend: Param[str] = field(default="native", ignore_default=True)
    """Decoder backend for SAE bottleneck: 'native' (EmbeddingBag) or 'sparsify' (Triton)."""

    aux_loss_weight: Param[float] = field(default=0.0, ignore_default=True)
    """Weight of auxiliary token reconstruction MSE loss during training."""

    normalize_codebook: Param[bool] = field(default=True, ignore_default=True)
    """Whether to enforce unit L2 norm on SAE dictionary vectors."""

    normalize_reconstruction: Param[bool] = field(default=False, ignore_default=True)
    """Whether to L2-normalize document representations after SAE reconstruction."""

    binary: Param[bool] = field(default=False, ignore_default=True)
    """Whether to use discrete binary activations (g_i = 1.0) in SAE bottleneck."""


class ModernBertMiceScorer(AbstractModuleScorer):
    """
    Experimaestro wrapper for ModernBERT MICE V2 Architecture.
    """

    hf_id: Param[str]
    """Hugging Face checkpoint identifier"""

    tokenizer: Param[MICEQueryDocTokenizer]
    """The tokenizer for independent Q/D processing"""

    n_contextualization_layers: Param[int] = field(default=6, ignore_default=True)
    """Number of bottom encoder layers that process query and document independently"""

    n_docs_ctx_layers: Param[Optional[int]] = field(default=None, ignore_default=True)
    """Number of bottom encoder layers for the document"""

    n_interaction_layers: Param[Optional[int]] = field(
        default=None, ignore_default=True
    )
    """Number of top encoder layers with cross-attention"""

    bound_bottom_layers: Param[bool] = field(default=True, ignore_default=True)
    """Whether to bound query and document encoding layers"""

    attn_implementation: Param[Optional[str]] = field(default=None, ignore_default=True)
    """Attention implementation (e.g. 'flash_attention_2', 'sdpa', 'eager')"""

    utility_pred: Param[bool] = field(default=False, ignore_default=True)
    """Whether to add a 2layer MLP utility predictor applied to the document hidden states before upper layers"""

    hard_pruning: Param[bool] = field(default=False, ignore_default=True)
    """Whether to hard-prune tokens with utility < hard_prune_threshold in Phase 2 training"""

    hard_prune_threshold: Param[float] = field(default=0.5, ignore_default=True)
    """Utility threshold below which tokens are hard-pruned in Phase 2 training (default 0.5)"""

    normalize_doc_embeds: Param[bool] = field(default=False, ignore_default=True)
    """Whether to L2-normalize document hidden states before utility prediction and upper interaction layers"""

    use_upper_rope: Param[bool] = field(default=True, ignore_default=True)
    """Whether to use Rotary Position Embedding (RoPE) for query tokens in upper interaction layers (disabled for documents)"""

    top_layers_doc_ln: Param[bool] = field(default=False, ignore_default=True)
    """Whether to use a document LayerNorm in top interaction layers and multiply token utilities post-LayerNorm"""

    bottom_final_norm: Param[bool] = field(default=True, ignore_default=True)
    """Whether to apply LayerNorm at the output of bottom contextualization layers"""

    top_final_norm: Param[bool] = field(default=False, ignore_default=True)
    """Whether to apply LayerNorm at the output of top interaction layers before classifier"""

    utility_temp: Param[float] = field(default=1.0, ignore_default=True)
    """Initial temperature for utility predictor sigmoid"""

    utility_bias: Param[float] = field(default=5.0, ignore_default=True)
    """Initial bias scalar for utility predictor output projection wo.bias"""

    gate_target: Param[str] = field(default="h", ignore_default=True)
    """Target representation for gating: 'h' (default, gate full document hidden states) or 'v' (gate only cross-attention Value vectors)"""

    use_hard_concrete: Param[bool] = field(default=False, ignore_default=True)
    """Whether to use Hard Concrete L0 distribution sampling for utility prediction"""

    hc_gamma: Param[float] = field(default=-0.1, ignore_default=True)
    """Hard concrete lower stretch parameter gamma (default -0.1)"""

    hc_zeta: Param[float] = field(default=1.1, ignore_default=True)
    """Hard concrete upper stretch parameter zeta (default 1.1)"""

    compress_dim: Param[float] = field(default=1.0, ignore_default=True)
    """Compression ratio (>=1.0) applied to hidden_size/intermediate_size/num_attention_heads of the top interaction layers only"""

    compress_init_option: Param[str] = field(default="seed", ignore_default=True)
    """How top interaction layers are initialized: 'seed' (load from the pretrained
    checkpoint when compress_dim == 1.0, else falls back to 'random'), 'random' (always
    skip seeding, keep each layer's own default init), 'random_projection', or
    'svd_projection' (both only meaningful when compress_dim > 1.0)"""

    use_cross_attn: Param[bool] = field(default=True, ignore_default=True)
    """Whether top layers use Cross+Self attention (True) or Concatenated Self-Attention only (False)"""

    head_type: Param[str] = field(default="linear", ignore_default=True)
    """Type of classification head pipeline: 'linear' (default, legacy single linear layer) or 'st_reranker' (ST pooling + dense + LayerNorm + dense)"""

    doc_bottleneck_dim: Param[Optional[int]] = field(default=None, ignore_default=True)
    """Bottleneck dimension for document token embeddings (d). If set, compresses document embeddings to d dimensions before storage/cross-attention."""

    sae_config: Param[Optional[SaeConfig]] = field(default=None, ignore_default=True)
    """Optional Sparse Autoencoder (SAE) configuration for document bottleneck."""

    doc_norm_mode: Param[str] = field(default="mean_l2", ignore_default=True)
    """Document embedding normalization mode: 'mean_l2' (center then L2) or 'l2' (pure L2)."""

    _version: Constant[str] = "2.0.2"

    hf_model: nn.Module

    @property
    def sae(self) -> Optional[SaeConfig]:
        return self.sae_config

    def freeze_utility(self):
        """Freezes utility predictor."""
        self.hf_model.freeze_utility()

    def freeze_bottom_layers(self):
        """Freezes bottom layers and embeddings."""
        self.hf_model.freeze_bottom_layers()

    def freeze_top_layers(self):
        """Freezes top interaction layers, rotary embeddings, adapter, and classification head."""
        self.hf_model.freeze_top_layers()

    def build_top_layers(
        self,
        compress_dim: Optional[float] = None,
        compress_init_option: Optional[str] = None,
        n_interaction_layers: Optional[int] = None,
        head_type: Optional[str] = None,
        doc_bottleneck_dim: Optional[int] = None,
    ):
        """Rebuilds top interaction layers on self.hf_model and synchronizes scorer parameters."""
        if not self._initialized:
            self.initialize()
        self.hf_model.build_top_layers(
            compress_dim=compress_dim,
            compress_init_option=compress_init_option,
            n_interaction_layers=n_interaction_layers,
            head_type=head_type,
            doc_bottleneck_dim=doc_bottleneck_dim,
        )
        if compress_dim is not None:
            self.compress_dim = compress_dim
        if compress_init_option is not None:
            self.compress_init_option = compress_init_option
        if n_interaction_layers is not None:
            self.n_interaction_layers = n_interaction_layers
        if head_type is not None:
            self.head_type = head_type
        if doc_bottleneck_dim is not None:
            self.doc_bottleneck_dim = doc_bottleneck_dim

    def apply_config_overrides(
        self,
        mice_config: ModernBertMiceConfig,
        source_path_or_id: Union[str, Path],
        check_attrs: Optional[List[str]] = None,
    ):
        """Applies parameters from self (the xpm Config source of truth) to mice_config,
        logging loud [MICE Config Override] warnings whenever a parameter differs from the checkpoint."""
        if check_attrs is None:
            check_attrs = [
                "n_contextualization_layers",
                "n_docs_ctx_layers",
                "n_interaction_layers",
                "bound_bottom_layers",
                "utility_pred",
                "hard_pruning",
                "hard_prune_threshold",
                "normalize_doc_embeds",
                "use_upper_rope",
                "top_layers_doc_ln",
                "bottom_final_norm",
                "top_final_norm",
                "utility_temp",
                "utility_bias",
                "gate_target",
                "use_hard_concrete",
                "hc_gamma",
                "hc_zeta",
                "compress_dim",
                "compress_init_option",
                "doc_bottleneck_dim",
                "doc_norm_mode",
                "use_cross_attn",
                "head_type",
            ]

        from experimaestro.core.arguments import FieldSpec

        for attr in check_attrs:
            if not hasattr(mice_config, attr):
                continue
            self_val = getattr(self, attr, None)
            if self_val is None or isinstance(self_val, FieldSpec):
                continue
            ckpt_val = getattr(mice_config, attr)
            if self_val != ckpt_val:
                logger.warning(
                    f"[MICE Config Override] Overriding checkpoint parameter '{attr}' "
                    f"from '{ckpt_val}' (saved in {source_path_or_id}/config.json) to '{self_val}' "
                    f"(specified on {self.__class__.__name__}). "
                    "This creates an architectural discrepancy with pre-trained weights and may require retraining!"
                )
                setattr(mice_config, attr, self_val)

        if self.sae_config is not None:
            for sae_attr in [
                "features",
                "k",
                "use_pre_bias",
                "backend",
                "aux_loss_weight",
                "normalize_codebook",
                "normalize_reconstruction",
                "binary",
            ]:
                hf_attr = f"doc_sae_{sae_attr}"
                if hasattr(mice_config, hf_attr):
                    self_val = getattr(self.sae_config, sae_attr)
                    ckpt_val = getattr(mice_config, hf_attr)
                    if self_val is not None and self_val != ckpt_val:
                        logger.warning(
                            f"[MICE Config Override] Overriding checkpoint parameter '{hf_attr}' "
                            f"from '{ckpt_val}' (saved in {source_path_or_id}/config.json) to '{self_val}' "
                            f"(specified on {self.__class__.__name__}.sae_config). "
                            "This creates an architectural discrepancy with pre-trained weights and may require retraining!"
                        )
                        setattr(mice_config, hf_attr, self_val)

        if self.attn_implementation is not None:
            ckpt_attn = getattr(mice_config, "_attn_implementation", None)
            if self.attn_implementation != ckpt_attn:
                logger.info(
                    f"[MICE Config] Setting _attn_implementation to {self.attn_implementation!r} "
                    f"(was {ckpt_attn!r} in {source_path_or_id})"
                )
                mice_config._attn_implementation = self.attn_implementation

    def __initialize__(self):
        super().__initialize__()
        logger.info("Initializing ModernBertMiceCrossEncoder")
        self.eval_sparsity_tracker: Optional[EvalSparsityAccumulator] = None
        self.tokenizer.initialize()

        from xpmir.text.huggingface.base import is_local_files_only

        loaded_config = AutoConfig.from_pretrained(
            self.hf_id,
            trust_remote_code=True,
            local_files_only=is_local_files_only(),
        )
        is_mice_model = (
            isinstance(loaded_config, ModernBertMiceConfig)
            or getattr(loaded_config, "model_type", None) == "modernbert_mice"
        )
        if is_mice_model:
            logger.info(f"Loaded existing MICE config from {self.hf_id}")
            mice_config = loaded_config

            self.apply_config_overrides(
                mice_config,
                source_path_or_id=self.hf_id,
            )
        else:
            logger.info(f"Building ModernBertMiceConfig from backbone {self.hf_id}")
            config_kwargs = loaded_config.to_dict()
            if self.attn_implementation is not None:
                config_kwargs["_attn_implementation"] = self.attn_implementation

            mice_config = ModernBertMiceConfig(
                n_contextualization_layers=self.n_contextualization_layers,
                n_docs_ctx_layers=self.n_docs_ctx_layers,
                n_interaction_layers=self.n_interaction_layers,
                bound_bottom_layers=self.bound_bottom_layers,
                utility_pred=self.utility_pred,
                hard_pruning=self.hard_pruning,
                hard_prune_threshold=self.hard_prune_threshold,
                normalize_doc_embeds=self.normalize_doc_embeds,
                use_upper_rope=self.use_upper_rope,
                top_layers_doc_ln=self.top_layers_doc_ln,
                bottom_final_norm=self.bottom_final_norm,
                top_final_norm=self.top_final_norm,
                utility_temp=self.utility_temp,
                utility_bias=self.utility_bias,
                gate_target=self.gate_target,
                use_hard_concrete=self.use_hard_concrete,
                hc_gamma=self.hc_gamma,
                hc_zeta=self.hc_zeta,
                compress_dim=self.compress_dim,
                compress_init_option=self.compress_init_option,
                doc_bottleneck_dim=self.doc_bottleneck_dim,
                doc_sae_features=self.sae_config.features if self.sae_config else None,
                doc_sae_k=self.sae_config.k if self.sae_config else None,
                doc_sae_use_pre_bias=self.sae_config.use_pre_bias
                if self.sae_config
                else True,
                doc_sae_backend=self.sae_config.backend
                if self.sae_config
                else "native",
                doc_sae_aux_loss_weight=self.sae_config.aux_loss_weight
                if self.sae_config
                else 0.0,
                doc_sae_normalize_codebook=self.sae_config.normalize_codebook
                if self.sae_config
                else True,
                doc_sae_normalize_reconstruction=self.sae_config.normalize_reconstruction
                if self.sae_config
                else False,
                doc_sae_binary=self.sae_config.binary if self.sae_config else False,
                doc_norm_mode=self.doc_norm_mode,
                use_cross_attn=self.use_cross_attn,
                head_type=self.head_type,
                **config_kwargs,
            )

        if is_mice_model:
            logger.info(f"Loading pretrained MICE weights from {self.hf_id}")
            hf_model = ModernBertMiceForSequenceClassification.from_pretrained(
                self.hf_id, config=mice_config
            )
        else:
            hf_model = ModernBertMiceForSequenceClassification(mice_config)

        self.add_module("hf_model", hf_model)

        attn_impl = getattr(hf_model.config, "_attn_implementation", "sdpa")
        if "flash" in str(attn_impl).lower():
            logger.info(
                f"Using Flash Attention 2 for MICE V2 ModernBERT (`{attn_impl}`)."
            )
        else:
            logger.warning(
                f"Flash Attention 2 is not enabled or available (using `{attn_impl}`). "
                "For optimal performance and unpadded attention, set `_attn_implementation='flash_attention_2'`."
            )

    def setup_with_fabric(self, fabric) -> torch.nn.Module:
        """Sets up the module with PyTorch Lightning Fabric, checking precision compatibility.

        If Fabric runs in float32 precision (precision is None or '32-true'), FlashAttention-2
        cannot execute and is automatically downgraded to 'sdpa'.

        Args:
            fabric: The PyTorch Lightning Fabric instance.

        Returns:
            torch.nn.Module: The Fabric-wrapped module proxy.
        """
        # extra check for FlashAttention-2 compatibility and fallback to SDPA if needed.
        fallback_fa2_if_incompatible_precision(self.hf_model, fabric)
        return super().setup_with_fabric(fabric)

    def encode_documents(
        self,
        doc_ids: torch.Tensor,
        doc_mask: Optional[torch.Tensor] = None,
        return_utilities: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, Optional[torch.Tensor]],
        Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
    ]:
        """Encode documents through bottom contextualization layers.

        See `ModernBertMiceForSequenceClassification.encode_documents`.
        """
        return self.hf_model.encode_documents(
            doc_ids=doc_ids, doc_mask=doc_mask, return_utilities=return_utilities
        )

    @property
    def model(self) -> torch.nn.Module:
        """Underlying torch module (self.hf_model) for Fabric FA2 compatibility."""
        return self.hf_model

    @property
    def dimension(self) -> int:
        """Token embedding dimension of bottom contextualization layers."""
        bottleneck = getattr(self.hf_model, "bottleneck", None)
        if bottleneck is not None:
            return bottleneck.storage_dim
        doc_bot_dim = getattr(self.hf_model.config, "doc_bottleneck_dim", None)
        if doc_bot_dim is not None and doc_bot_dim > 0:
            return doc_bot_dim
        top_config = getattr(self.hf_model, "top_config", self.hf_model.config)
        return getattr(top_config, "hidden_size", 768)

    def document_token_embeddings(
        self, records: List[IDTextRecord], max_doc_length: Optional[int] = None
    ) -> List[torch.Tensor]:
        """Encode a batch of documents and return per-token embeddings filtering padding out.

        Matches the MultiVectorEncoder duck-typed protocol for PlaidIndexBuilder.
        """
        effective_max_doc_len = (
            max_doc_length
            if max_doc_length is not None
            else self.tokenizer.max_doc_length
        )
        options = TokenizerOptions(max_length=effective_max_doc_len)
        tokenized = self.batch_tokenize(
            records, options=options, input_nature=QueryDocInput.DOCUMENT
        )
        if tokenized.ids.device != self.device:
            tokenized = tokenized.to(self.device)
        encoded, doc_mask = self.encode_documents(tokenized.ids, tokenized.mask)
        bottleneck = getattr(self.hf_model, "bottleneck", None)
        if bottleneck is not None:
            encoded = bottleneck.pack(encoded)
        # Apply post-pruning doc_mask returned by encode_documents (which matches encoded.shape[1])
        if doc_mask is not None:
            mask = doc_mask.to(encoded.device).bool()
        elif tokenized.mask is not None:
            mask = tokenized.mask.to(encoded.device).bool()
        else:
            mask = None
        if mask is None:
            return [encoded[i] for i in range(encoded.shape[0])]
        return [encoded[i][mask[i]] for i in range(encoded.shape[0])]

    def get_document_encoder(
        self, max_doc_length: Optional[int] = None
    ) -> TextEncoderBase:
        """Returns a document encoder for fast-plaid index building."""
        model_cfg = getattr(self, "config", self)
        return MiceV2DocumentEncoder.C(model=model_cfg, max_doc_length=max_doc_length)

    def get_query_encoder(
        self, max_query_length: Optional[int] = None
    ) -> AbstractModuleScorer:
        """Returns a query encoder for fast-plaid search, optionally overriding max_query_length."""
        if max_query_length is None:
            return self
        model_cfg = getattr(self, "config", self)
        return MiceV2QueryEncoder.C(model=model_cfg, max_query_length=max_query_length)

    def encode_queries(
        self, query_ids: torch.Tensor, query_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Encode queries through bottom contextualization layers.

        Returns (q_hidden, query_mask), see `ModernBertMiceForSequenceClassification.encode_queries`.
        """
        return self.hf_model.encode_queries(query_ids=query_ids, query_mask=query_mask)

    def query_token_embeddings(
        self, records: List[IDTextRecord], max_query_length: Optional[int] = None
    ) -> torch.Tensor:
        """Returns a dense (batch, query_maxlen, dim) query embedding tensor
        for genuine ColBERT-style search via fast-plaid, with padding
        positions zeroed out so they contribute ~0 to MaxSim regardless of
        document token (MICE's bottom layers were never trained with
        ColBERT's [MASK]-token query-augmentation convention, so we don't
        attempt to replicate it here).

        This makes `ModernBertMiceScorer` itself directly usable as
        `xpmir.index.plaid.PlaidRetriever.encoder` (it's already an
        `AbstractModuleScorer`, which is what that Param expects).
        """
        effective_max_q_len = (
            max_query_length
            if max_query_length is not None
            else self.tokenizer.max_query_length
        )
        options = TokenizerOptions(max_length=effective_max_q_len)
        tokenized = self.batch_tokenize(
            records, options=options, input_nature=QueryDocInput.QUERY
        )
        if tokenized.ids.device != self.device:
            tokenized = tokenized.to(self.device)
        q_hidden, q_mask = self.encode_queries(tokenized.ids, tokenized.mask)
        return q_hidden * q_mask.unsqueeze(-1).to(q_hidden.dtype)

    def batch_tokenize(
        self,
        input_records: BaseItems,
        options=None,
        input_nature: QueryDocInput = QueryDocInput.PAIRS,
    ) -> MICETokenizedTexts:
        return self.tokenizer.tokenize(
            input_records, options=options, input_nature=input_nature
        )

    def get_tokenizer_fn(self):
        return self.batch_tokenize

    def forward(
        self,
        inputs: Optional[BaseItems] = None,
        tokenized: Optional[MICETokenizedTexts] = None,
        doc_hidden_states: Optional[List[torch.Tensor]] = None,
        doc_utilities: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        if inputs is None and tokenized is None:
            raise ValueError("Either raw inputs or tokenized inputs must be provided.")

        if tokenized is None:
            tokenized = self.batch_tokenize(inputs, input_nature=QueryDocInput.PAIRS)

        tokenized_q = to_device(tokenized.tokenized_q, self.device)

        if doc_hidden_states is not None:
            # Decompressed document token embeddings from fast-plaid index (list of 2D tensors [doc_len, dim])
            doc_tensors = [to_device(d, self.device) for d in doc_hidden_states]
            max_d_len = max(d.shape[0] for d in doc_tensors)
            batch_size = len(doc_tensors)
            dim = doc_tensors[0].shape[-1]

            doc_hidden = torch.zeros(
                (batch_size, max_d_len, dim),
                dtype=doc_tensors[0].dtype,
                device=self.device,
            )
            doc_mask = torch.zeros(
                (batch_size, max_d_len),
                dtype=torch.long,
                device=self.device,
            )
            for i, d in enumerate(doc_tensors):
                seq_len = d.shape[0]
                doc_hidden[i, :seq_len] = d
                doc_mask[i, :seq_len] = 1

            padded_doc_utilities = None
            if doc_utilities is not None:
                if len(doc_utilities) != batch_size:
                    raise ValueError(
                        f"doc_utilities length ({len(doc_utilities)}) does not match "
                        f"doc_hidden_states batch size ({batch_size})."
                    )
                padded_doc_utilities = torch.zeros(
                    (batch_size, max_d_len, 1),
                    dtype=doc_tensors[0].dtype,
                    device=self.device,
                )
                for i, u in enumerate(doc_utilities):
                    u_t = to_device(u, self.device)
                    if u_t.ndim == 1:
                        u_t = u_t.unsqueeze(-1)
                    if u_t.shape != (doc_tensors[i].shape[0], 1):
                        raise ValueError(
                            f"doc_utilities[{i}] shape {tuple(u_t.shape)} does not match "
                            f"doc_hidden_states[{i}] length {doc_tensors[i].shape[0]}."
                        )
                    padded_doc_utilities[i, : u_t.shape[0]] = u_t.to(
                        padded_doc_utilities.dtype
                    )

            out = self.hf_model(
                query_ids=tokenized_q.ids,
                query_mask=tokenized_q.mask,
                doc_hidden=doc_hidden,
                doc_mask=doc_mask,
                doc_utilities=padded_doc_utilities,
            )
            target_doc_mask = doc_mask
        else:
            tokenized_docs = to_device(tokenized.tokenized_docs, self.device)
            out = self.hf_model(
                query_ids=tokenized_q.ids,
                query_mask=tokenized_q.mask,
                doc_ids=tokenized_docs.ids,
                doc_mask=tokenized_docs.mask,
            )
            target_doc_mask = tokenized_docs.mask

        info = TrainerContext.current()

        if info is not None:
            if getattr(out, "utilities", None) is not None:
                for hook in info.hooks(UtilityRegularizer):
                    hook(
                        info,
                        out.utilities,
                        doc_mask=target_doc_mask,
                        p_active=getattr(out, "p_active", None),
                        doc_hidden=getattr(out, "doc_hidden", None),
                        hf_model=self.hf_model,
                    )

                for hook in info.hooks(GatedValueRegularizer):
                    hook(
                        info,
                        self.hf_model,
                        out.utilities,
                        getattr(out, "doc_hidden", None),
                        doc_mask=target_doc_mask,
                    )

            if getattr(out, "sae_aux", None) is not None:
                for hook in info.hooks(BinarySAERegularizer):
                    hook(
                        info,
                        out.sae_aux,
                        doc_mask=target_doc_mask,
                        utilities=getattr(out, "utilities", None),
                        hf_model=self.hf_model,
                    )
        elif self.training and getattr(out, "utilities", None) is not None:
            if not getattr(self, "_warned_missing_context", False):
                logger.warning(
                    "[ModernBertMiceScorer] Model is in training mode (self.training=True) and "
                    "utilities were computed, but no active TrainerContext was found via "
                    "TrainerContext.current(). Regularization hooks (UtilityRegularizer, "
                    "GatedValueRegularizer) will NOT execute! "
                    "Wrap your execution block in 'with context:' or 'with context.losses():'."
                )
                self._warned_missing_context = True

        if (
            not self.training
            and getattr(self, "eval_sparsity_tracker", None) is not None
            and getattr(out, "utilities", None) is not None
        ):
            logger.debug(
                "[ModernBertMiceScorer] Updating eval_sparsity_tracker during evaluation forward pass"
            )
            self.eval_sparsity_tracker.update(out.utilities, doc_mask=target_doc_mask)

        return out.logits.squeeze(-1)

    def hub_readme_sections(self) -> List["ReadmeSection"]:
        """Returns structured README sections (main card template + separate evaluations section)."""
        from xpm_torch.module import ReadmeSection
        from xpm_torch.utils import count_safetensors_params, format_num_params
        from huggingface_hub import ModelCard, ModelCardData

        sections = []
        template_path = Path(__file__).parent / "Micev2Card.md"

        config = getattr(self, "__config__", None)

        export_dir = getattr(self, "_last_export_dir", None) or (
            getattr(config, "_last_export_dir", None) if config else None
        )
        total_params_str = "N/A"
        if export_dir:
            st_path = Path(export_dir) / "model.safetensors"
            if st_path.is_file():
                try:
                    num_params = count_safetensors_params(st_path)
                    total_params_str = (
                        f"{num_params:,} ({format_num_params(num_params)})"
                    )
                except Exception as e:
                    logger.warning(
                        f"Could not compute parameter count from safetensors: {e}"
                    )

        metadata = (
            getattr(self, "_export_metadata", None)
            or (getattr(config, "_export_metadata", {}) if config else {})
            or {}
        )
        base_name = getattr(self, "hf_id", "ModernBERT")
        model_name = (
            getattr(self, "model_name", None)
            or (getattr(config, "model_name", None) if config else None)
            or (Path(export_dir).name if export_dir else "MICE v2 Model")
        )

        cfg = (
            getattr(self.hf_model, "config", None)
            if hasattr(self, "hf_model")
            else None
        )
        n_ctx = getattr(
            cfg,
            "n_contextualization_layers",
            getattr(self, "n_contextualization_layers", 2),
        )
        n_inter = getattr(
            cfg,
            "n_interaction_layers",
            getattr(self, "n_interaction_layers", None),
        )
        if n_inter is None and cfg is not None:
            n_inter = getattr(cfg, "num_hidden_layers", 0) - n_ctx

        # 1. Main Model Card Section (from Micev2Card.md template)
        if template_path.exists():
            card_data = ModelCardData(
                language="en",
                license="apache-2.0",
                base_model=str(base_name),
                model_name=str(model_name),
                pipeline_tag="text-classification",
            )
            training_strat = metadata.get("training_strat") or metadata.get(
                "loss", "N/A"
            )
            card = ModelCard.from_template(
                card_data,
                template_path=str(template_path),
                base=str(base_name),
                model_id=str(model_name),
                total_parameters=total_params_str,
                n_contextualization_layers=n_ctx,
                n_interaction_layers=n_inter,
                training_strat=training_strat,
                loss=metadata.get("loss", "N/A"),
            )
            sections.append(ReadmeSection(key="model_card", content=card.content))

        # 2. Separate Evaluations Section (positioned after model_card)
        results_md = metadata.get("results")
        if results_md:
            retriever = metadata.get("retriever") or "naver/splade-v3-distilbert"
            k = metadata.get("k") or 100
            if k == "N/A":
                k = 100
            eval_content = f"## Evaluations\n\nWe provide evaluations of this cross-encoder re-ranking top {k} of `{retriever}`:\n\n{results_md}"
            sections.append(
                ReadmeSection(
                    key="evaluations",
                    after="model_card",
                    content=eval_content,
                )
            )

        # 3. Optional Pipeline DAG Section (enabled via export_dag in MiceV2_FineTuning)
        if metadata.get("export_dag"):
            try:
                from experimaestro.ui.graph import load_serialized_graph, to_mermaid

                if export_dir and (Path(export_dir) / "experimaestro.json").is_file():
                    graph = load_serialized_graph(
                        Path(export_dir) / "experimaestro.json"
                    )
                    mmd = to_mermaid(graph)
                    dag_content = f"## Pipeline DAG\n\n```mermaid\n{mmd}\n```\n"
                    sections.append(
                        ReadmeSection(
                            key="pipeline_dag",
                            after="evaluations" if results_md else "model_card",
                            content=dag_content,
                        )
                    )
            except Exception as e:
                logger.debug(f"Failed to generate pipeline DAG for model card: {e}")

        return sections

    def write_hub_extras(
        self,
        save_directory: Path,
        tb_path: Optional[Union[str, Path]] = None,
    ):
        """Called by TorchHFHub during model export."""

        save_path = Path(save_directory)
        self._last_export_dir = save_path
        self.save_model(save_path)
        self._write_st_metadata(save_path)

        # Copy TensorBoard log directory if available
        tb_dir = (
            Path(tb_path)
            if tb_path
            else getattr(self, "_tb_path", None)
            or (
                Path(self._export_metadata["tb_path"])
                if hasattr(self, "_export_metadata")
                and isinstance(self._export_metadata, dict)
                and self._export_metadata.get("tb_path")
                else None
            )
        )

        if tb_dir and Path(tb_dir).exists():
            target_tb_dir = save_path / "runs"
            try:
                if target_tb_dir.exists():
                    shutil.rmtree(target_tb_dir)
                shutil.copytree(tb_dir, target_tb_dir, symlinks=False)
                logger.info(f"Copied TensorBoard logs from {tb_dir} to {target_tb_dir}")
            except Exception as e:
                logger.warning(
                    f"Failed to copy TensorBoard logs to {target_tb_dir}: {e}"
                )
        else:
            logger.warning(
                f"No TensorBoard log directory found for model export (searched tb_path={tb_path}, _tb_path={getattr(self, '_tb_path', None)}, export_dir={self._last_export_dir})"
            )

    def _write_st_metadata(self, save_directory: Path):
        """Write native SentenceTransformers metadata files for CrossEncoder compatibility."""
        import json

        save_directory = Path(save_directory)

        # 1. modules.json
        modules = [
            {
                "idx": 0,
                "name": "0",
                "path": "",
                "type": "sentence_transformers.base.modules.transformer.Transformer",
            }
        ]
        (save_directory / "modules.json").write_text(json.dumps(modules, indent=2))

        # 2. config_sentence_transformers.json
        st_config = {
            "activation_fn": "torch.nn.modules.linear.Identity",
            "default_prompt_name": None,
            "model_type": "CrossEncoder",
            "prompts": {
                "query": "[Q] ",
                "document": "[D] ",
            },
        }
        (save_directory / "config_sentence_transformers.json").write_text(
            json.dumps(st_config, indent=2)
        )

        # 3. sentence_bert_config.json
        # Both "text" and "message" modalities must be declared:
        # "text" allows ST's CrossEncoder input validator to accept raw text pair inputs,
        # while "message" causes ST's Transformer.preprocess to automatically route
        # (query, document) pairs into structured messages formatted by chat_template.jinja.
        sb_config = {
            "transformer_task": "sequence-classification",
            "modality_config": {
                "text": {
                    "method": "forward",
                    "method_output_name": "logits",
                },
                "message": {
                    "method": "forward",
                    "method_output_name": "logits",
                    "format": "flat",
                },
            },
            "module_output_name": "scores",
        }
        (save_directory / "sentence_bert_config.json").write_text(
            json.dumps(sb_config, indent=2)
        )

        # 4. chat_template.jinja
        # ModernBERT BPE whitespace rules:
        # Do not include leading spaces before '[CLS]' or '[Q]' or trailing spaces before '[SEP]',
        # otherwise ModernBERT tokenizes ' [Q]' as token 544 instead of 60 ('['), altering representations.
        chat_template = (
            "{%- set instruction = messages | selectattr('role', 'eq', 'system') | map(attribute='content') | first | default('') -%}\n"
            "{%- set query_text = messages | selectattr('role', 'eq', 'query') | map(attribute='content') | first -%}\n"
            "{%- set document_text = messages | selectattr('role', 'eq', 'document') | map(attribute='content') | first -%}\n"
            "{{- '[CLS]' -}}\n"
            "{%- if instruction -%}{{ instruction }} {%- endif -%}\n"
            "{{- '[Q] ' + query_text + '[SEP][D] ' + document_text + '[SEP]' -}}"
        )
        (save_directory / "chat_template.jinja").write_text(
            chat_template, encoding="utf-8"
        )

        # 5. Update tokenizer_config.json with chat_template if present
        tok_cfg_path = save_directory / "tokenizer_config.json"
        if tok_cfg_path.is_file():
            try:
                tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
                tok_cfg["chat_template"] = chat_template
                tok_cfg_path.write_text(json.dumps(tok_cfg, indent=2), encoding="utf-8")
            except Exception as e:
                logger.warning(
                    f"Failed to update tokenizer_config.json with chat_template: {e}"
                )

    def export_to_st(
        self,
        save_directory: str,
        repo_id: Optional[str] = None,
        metadata: Optional[dict] = None,
        tb_path: Optional[Union[str, Path]] = None,
        retriever: Optional[str] = None,
        k: Optional[Union[int, str]] = None,
        training_strat: Optional[str] = None,
    ):
        """Export model in Sentence Transformers compatible format, including model card."""
        from xpm_torch.module import assemble_readme_sections

        save_path = Path(save_directory)
        self._last_export_dir = save_path
        if repo_id:
            self.model_name = repo_id

        current_metadata = dict(getattr(self, "_export_metadata", {}) or {})
        if metadata:
            current_metadata.update(metadata)
        if retriever:
            current_metadata["retriever"] = retriever
        if k:
            current_metadata["k"] = k
        if training_strat:
            current_metadata["training_strat"] = training_strat
            current_metadata.setdefault("loss", training_strat)
        if tb_path:
            current_metadata["tb_path"] = str(tb_path)
            self._tb_path = Path(tb_path)

        self._export_metadata = current_metadata

        self.write_hub_extras(save_path, tb_path=tb_path)
        self._write_st_metadata(save_path)
        sections = self.hub_readme_sections()
        if sections:
            readme = assemble_readme_sections([], sections)
            (save_path / "README.md").write_text(readme)

        logger.info(f"Model exported for Sentence Transformers at {save_path}")

    def save_model(self, path: Path):
        """Save the model architecture config, state dict weights, and tokenizer to directory."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Disconnect base model remote reference to prevent HF Hub network requests on reload
        model_name_id = getattr(self, "hf_id", path.name)
        self.hf_model.config._name_or_path = model_name_id
        if hasattr(self.hf_model.config, "base_model_name_or_path"):
            self.hf_model.config.base_model_name_or_path = model_name_id

        # Set default ST activation function in config to Identity (raw logits)
        self.hf_model.config.sbert_ce_default_activation_function = (
            "torch.nn.modules.linear.Identity"
        )
        self.hf_model.config.sentence_transformers = {
            "activation_fn": "torch.nn.modules.linear.Identity"
        }

        # Normalize binary SAE encoder rows before saving so exported checkpoints match inference
        if isinstance(
            getattr(self.hf_model, "bottleneck", None), BinaryTopKSAEDocumentBottleneck
        ):
            self.hf_model.bottleneck.normalize_encoder_weights_()
            logger.info(
                "[ModernBertMiceScorer] Row-normalized BinaryTopKSAEEncoder W_enc before saving."
            )

        # 1. Save HF model (config.json + model.safetensors file)
        self.hf_model.save_pretrained(path, safe_serialization=True)
        logger.info(f"Saved ModernBERT MICE model configuration and weights to {path}")

        # 2. Save tokenizer
        if hasattr(self.tokenizer, "save_pretrained"):
            if hasattr(self.tokenizer, "name_or_path"):
                self.tokenizer.name_or_path = str(path)
            self.tokenizer.save_pretrained(path)
            logger.info(f"Saved tokenizer to {path}")
        elif (
            hasattr(self.tokenizer, "tokenizer")
            and self.tokenizer.tokenizer is not None
        ):
            self.tokenizer.tokenizer.name_or_path = str(path)
            self.tokenizer.tokenizer.save_pretrained(path)
            logger.info(f"Saved tokenizer to {path}")
        else:
            logger.warning(
                f"Could not save tokenizer to {path}: no `save_pretrained` method found on tokenizer {type(self.tokenizer)}"
            )

    def load_model(self, path: Path, ignore_top: bool = False):
        """Load model architecture config, state dict weights, and tokenizer from directory."""
        path = Path(path)
        if path.is_file():
            # Always try to load from the parent directory if a file is provided
            path = path.parent

        if not path.exists():
            raise FileNotFoundError(f"Model directory '{path}' does not exist.")

        if not self._initialized:
            if (path / "config.json").exists():
                logger.info(f"Loading MICE config from {path / 'config.json'}")
                mice_config = AutoConfig.from_pretrained(path)
                self.apply_config_overrides(mice_config, source_path_or_id=path)

                hf_model = ModernBertMiceForSequenceClassification(mice_config)
                self.add_module("hf_model", hf_model)
                self.eval_sparsity_tracker = None
                self._initialized = True
            else:
                self.initialize()

            if hasattr(self, "fabric") and self.fabric is not None:
                self.hf_model.to(self.fabric.device)
        else:
            if (path / "config.json").exists():
                logger.info(
                    f"Loading checkpoint weights into initialized MICE model from {path} (device: {self.device})"
                )
                mice_config = AutoConfig.from_pretrained(path)
                self.apply_config_overrides(mice_config, source_path_or_id=path)

        # Ensure tokenizer is initialized in the main process before DataLoader workers fork
        if (path / "tokenizer_config.json").exists() or (
            path / "tokenizer.json"
        ).exists():
            self.tokenizer.model_id = str(path)
        if not self.tokenizer._initialized:
            self.tokenizer.initialize()

        if (path / "model" / "model.safetensors").exists() or (
            path / "model" / "pytorch_model.bin"
        ).exists():
            path = path / "model"

        def _load_and_validate(sd, filename):
            for old_k, new_k in [
                ("classifier.weight", "output_modules.dense_score.linear.weight"),
                ("classifier.bias", "output_modules.dense_score.linear.bias"),
                ("top_final_norm.weight", "output_modules.norm.norm.weight"),
                ("top_final_norm.bias", "output_modules.norm.norm.bias"),
            ]:
                if old_k in sd and new_k not in sd:
                    sd[new_k] = sd.pop(old_k)

            top_prefixes = (
                "top_layers.",
                "output_modules.",
                "classifier.",
                "adapter.",
            )
            if ignore_top:
                logger.info(
                    "[load_model] ignore_top=True: Discarding checkpoint top interaction layers and head weights."
                )
                for k in list(sd.keys()):
                    if k.startswith(top_prefixes):
                        sd.pop(k)

            # PyTorch load_state_dict will natively raise RuntimeError on any size mismatch
            load_res = self.hf_model.load_state_dict(sd, strict=False)
            if load_res.unexpected_keys:
                logger.warning(
                    "[load_model] Unexpected keys in state_dict from %s: %s",
                    filename,
                    load_res.unexpected_keys,
                )
            if load_res.missing_keys:
                ignored_prefixes = [
                    "utility_predictor",
                    "doc_compress",
                    "doc_decompress",
                    "bottleneck",
                ]
                if ignore_top:
                    ignored_prefixes.extend(
                        ["top_layers", "output_modules", "classifier", "adapter"]
                    )

                critical_missing = [
                    k
                    for k in load_res.missing_keys
                    if not any(k.startswith(prefix) for prefix in ignored_prefixes)
                ]
                if critical_missing:
                    raise RuntimeError(
                        f"Critical weights missing when loading from {filename}: {critical_missing}"
                    )
                logger.debug(
                    "[load_model] Non-critical keys missing when loading from %s (newly initialized): %s",
                    filename,
                    load_res.missing_keys,
                )
            logger.info("Loaded weights from %s", path / filename)

        if (path / "model.safetensors").exists():
            from safetensors.torch import load_file

            state_dict = load_file(path / "model.safetensors")
            _load_and_validate(state_dict, "model.safetensors")
        elif (path / "pytorch_model.bin").exists():
            state_dict = torch.load(path / "pytorch_model.bin", map_location="cpu")
            _load_and_validate(state_dict, "pytorch_model.bin")
        else:
            super().load_model(path)

    def loader_config(self, path: Path, *, settings=None) -> "SimpleModuleLoader":
        return SimpleModuleLoader.C(value=self, path=path, settings=settings)


class MiceV2DocumentEncoder(TextEncoderBase):
    """Document encoder for ModernBERT MICE v2, interfacing with PlaidIndexBuilder."""

    model: Param[ModernBertMiceScorer]
    max_doc_length: Param[Optional[int]] = field(default=None, ignore_default=True)
    """Maximum number of tokens to store per document in PLAID index. If None, defaults to model's tokenizer max_doc_length."""

    def __initialize__(self) -> None:
        super().__initialize__()
        self.model.initialize()

    @property
    def dimension(self):
        bottleneck = getattr(self.model.hf_model, "bottleneck", None)
        if bottleneck is not None:
            return bottleneck.storage_dim
        doc_bot_dim = getattr(self.model.hf_model.config, "doc_bottleneck_dim", None)
        if doc_bot_dim is not None and doc_bot_dim > 0:
            return doc_bot_dim
        top_config = getattr(
            self.model.hf_model, "top_config", self.model.hf_model.config
        )
        return getattr(top_config, "hidden_size", 768)

    @staticmethod
    def _token_mask(output: TokensRepresentationOutput) -> Optional[torch.Tensor]:
        mask = output.tokenized.mask
        if mask is None:
            return None
        return mask.to(output.value.device).bool()

    def document_token_embeddings(
        self, records: List[IDTextRecord]
    ) -> List[torch.Tensor]:
        """Encode a batch of documents and return per-token embeddings filtering padding out."""
        output = self.encode_documents(records)
        mask = self._token_mask(output)
        value = output.value
        if mask is None:
            return [value[i] for i in range(value.shape[0])]
        return [value[i][mask[i]] for i in range(value.shape[0])]

    def encode_documents(
        self, records: List[IDTextRecord]
    ) -> TokensRepresentationOutput:
        effective_max_doc_len = (
            self.max_doc_length
            if self.max_doc_length is not None
            else self.model.tokenizer.max_doc_length
        )
        options = TokenizerOptions(max_length=effective_max_doc_len)
        output = self(records, options=options)
        return output

    def forward(
        self,
        inputs: List[IDTextRecord],
        *args,
        options: Optional[TokenizerOptions] = None,
    ) -> EncoderOutput:
        assert len(args) == 0, "Unhandled extra arguments"
        tokenized = self.model.batch_tokenize(
            inputs, options=options, input_nature=QueryDocInput.DOCUMENT
        )
        if tokenized.ids.device != self.model.device:
            tokenized = tokenized.to(self.model.device)
        encoded, doc_mask = self.model.encode_documents(tokenized.ids, tokenized.mask)
        bottleneck = getattr(self.model.hf_model, "bottleneck", None)
        if bottleneck is not None:
            encoded = bottleneck.pack(encoded)
        # Hard pruning shortens encoded's sequence dimension, so the mask returned
        # downstream must reflect the post-pruning mask, not the original tokenizer mask.
        # NOTE: can't use `tokenized._replace(mask=...)` here -- TokenizedTexts overrides
        # __len__ to return len(self.ids) (the batch size) instead of the field count,
        # which breaks NamedTuple._make()'s internal `len(result) != num_fields` check.
        tokenized = TokenizedTexts(**{**tokenized._asdict(), "mask": doc_mask})
        return TokensEncoderOutput(tokenized, encoded)


class MiceV2QueryEncoder(AbstractModuleScorer):
    """Query encoder adapter for ModernBertMiceScorer with custom max_query_length for PLAID search."""

    model: Param[ModernBertMiceScorer]
    max_query_length: Param[Optional[int]] = field(default=None, ignore_default=True)
    """Maximum number of query tokens for PLAID search. If None, defaults to model's tokenizer max_query_length."""

    def __initialize__(self) -> None:
        super().__initialize__()
        self.model.initialize()

    @property
    def device(self):
        return self.model.device

    def query_token_embeddings(self, records: List[IDTextRecord]) -> torch.Tensor:
        return self.model.query_token_embeddings(
            records, max_query_length=self.max_query_length
        )


def mice_v2_scorer(
    hf_id: str = "jhu-clsp/ettin-encoder-17m",
    n_contextualization_layers: int = 4,
    n_docs_ctx_layers: Optional[int] = None,
    n_interaction_layers: Optional[int] = None,
    bound_bottom_layers: bool = True,
    attn_implementation: Optional[str] = None,
    utility_pred: bool = False,
    hard_pruning: Optional[bool] = None,
    hard_prune_threshold: float = 0.5,
    normalize_doc_embeds: bool = False,
    use_upper_rope: bool = True,
    top_layers_doc_ln: bool = False,
    bottom_final_norm: bool = True,
    top_final_norm: bool = False,
    utility_temp: float = 1.0,
    utility_bias: float = 5.0,
    gate_target: str = "h",
    use_hard_concrete: bool = False,
    hc_gamma: float = -0.1,
    hc_zeta: float = 1.1,
    compress_dim: float = 1.0,
    compress_init_option: str = "seed",
    doc_bottleneck_dim: Optional[int] = None,
    sae_config: Optional[SaeConfig] = None,
    doc_norm_mode: str = "mean_l2",
    use_cross_attn: bool = True,
    head_type: str = "linear",
    max_query_length: Optional[int] = None,
    max_doc_length: Optional[int] = None,
    max_length: int = 512,
    query_prompt: Optional[str] = None,
    doc_prompt: Optional[str] = None,
    freeze_bottom_layers: bool = False,
) -> Tuple[ModernBertMiceScorer, List[LightweightTask]]:
    """
    Factory function for ModernBERT MICE V2 scorer.

    `compress_init_option="seed"` has fallback logic (seed from the pretrained
    checkpoint when compress_dim == 1.0, else fall back to "random") that's
    resolved here rather than later inside `InitMICEV2ModernBERTFromHFID.execute()`,
    so the *resolved* value is what actually lands in the returned
    `ModernBertMiceScorer`'s Param and thus its experimaestro identifier. This
    means e.g. `compress_dim=2.0, compress_init_option="seed"` and
    `compress_dim=2.0, compress_init_option="random"` -- which are functionally
    identical, since "seed" always falls back to "random" once compress_dim !=
    1.0 -- build the *same* scorer config and hash to the same task, so a grid
    search sweeping both doesn't waste compute training the same model twice.
    """
    if compress_init_option == "seed" and compress_dim != 1.0:
        compress_init_option = "random"

    if hard_pruning is None:
        hard_pruning = True if use_hard_concrete else False

    is_slideon = is_slideon_checkpoint(hf_id)
    if is_slideon:
        if sae_config is None:
            sae_config = SaeConfig.C(features=32768, k=32)
        doc_norm_mode = "l2"

    tokenizer = MICEQueryDocTokenizer.C(
        model_id=hf_id,
        max_query_length=max_query_length,
        max_doc_length=max_doc_length,
        max_length=max_length,
        query_prompt=query_prompt,
        doc_prompt=doc_prompt,
    )

    scorer = ModernBertMiceScorer.C(
        hf_id=hf_id,
        tokenizer=tokenizer,
        n_contextualization_layers=n_contextualization_layers,
        n_docs_ctx_layers=n_docs_ctx_layers,
        n_interaction_layers=n_interaction_layers,
        bound_bottom_layers=bound_bottom_layers,
        attn_implementation=attn_implementation,
        utility_pred=utility_pred,
        hard_pruning=hard_pruning,
        hard_prune_threshold=hard_prune_threshold,
        normalize_doc_embeds=normalize_doc_embeds,
        use_upper_rope=use_upper_rope,
        top_layers_doc_ln=top_layers_doc_ln,
        bottom_final_norm=bottom_final_norm,
        top_final_norm=top_final_norm,
        utility_temp=utility_temp,
        utility_bias=utility_bias,
        gate_target=gate_target,
        use_hard_concrete=use_hard_concrete,
        hc_gamma=hc_gamma,
        hc_zeta=hc_zeta,
        compress_dim=compress_dim,
        compress_init_option=compress_init_option,
        doc_bottleneck_dim=doc_bottleneck_dim,
        sae_config=sae_config,
        doc_norm_mode=doc_norm_mode,
        use_cross_attn=use_cross_attn,
        head_type=head_type,
    )

    if is_slideon:
        init_task = InitMiceFromSlideOn.C(
            scorer=scorer,
            slideon_source=hf_id,
            freeze_bottom_layers=freeze_bottom_layers,
        )
    else:
        init_task = InitMICEV2ModernBERTFromHFID.C(
            scorer=scorer,
            freeze_bottom_layers=freeze_bottom_layers,
        )

    return scorer, [init_task]
