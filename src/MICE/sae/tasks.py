"""Experimaestro Tasks for token extraction and Sparse Autoencoder training."""

import json
import logging
import math
from pathlib import Path
import random
from typing import Any, List, Optional

import torch
from experimaestro import Config, Meta, Param, PathGenerator, Task, field, tqdm
from xpm_torch import ModuleLoader
from xpm_torch.configuration import FabricConfiguration

from MICE.sae.config import SAERecipeTaskConfig
from MICE.sae.data import (
    MICEPretrainedTokenExtractor,
    TokenBatches,
    TokenCache,
    stream_document_texts,
)
from MICE.sae.model import TopKSAE

logger = logging.getLogger("mice.sae.tasks")


class SAETokenCache(Config):
    """Path and structural metadata for cached token representations."""

    path: Param[Path]
    """Path to the token cache directory containing tokens.bin and manifest.json."""

    d_model: Param[int]
    """Hidden dimension of the extracted tokens."""

    total_tokens: Param[int]
    """Total number of cached token representations."""


class PrepareSAETokens(Task):
    """Extracts and writes document representations from a pretrained MICE model to disk.

    Enforces strict token limits (max_cached_tokens) to prevent disk explosion
    while ensuring reproducible representation spaces.
    """

    load_from_experiment: Param[str]
    """Pretrained MICE checkpoint/experiment to load contextualized representations from."""

    dataset_source: Param[str] = field(
        default="cross_encoder.ettin_reranker_v1_data", ignore_default=True
    )
    """Dataset source for document streaming (Datamaestro identifier)."""

    max_cached_tokens: Param[int] = field(default=10_000_000, ignore_default=True)
    """Maximum number of tokens to extract and store in the cache."""

    max_doc_length: Param[int] = field(default=512, ignore_default=True)
    """Maximum document length for tokenization during extraction."""

    ettin_subsets: Param[Optional[List[str]]] = field(default=None, ignore_default=True)
    """Optional list of subset names (e.g. ['agnews', 'scidocs']) to restrict token extraction."""

    model_loader: Param[Optional[ModuleLoader]] = field(
        default=None, ignore_default=True
    )
    """Optional explicit ModuleLoader (if already resolved in the DAG)."""

    encode_batch_size: Meta[int] = field(default=64, ignore_default=True)
    """Document batch size for inference through the pretrained MICE bottom layers."""

    cache_dir: Meta[Path] = field(default_factory=PathGenerator("token_cache"))
    """Output directory for tokens.bin and manifest.json."""

    fabric_config: Meta[FabricConfiguration] = field(
        default_factory=FabricConfiguration.C
    )
    """Fabric configuration for device management and mixed-precision inference."""

    @classmethod
    def from_recipe(
        cls,
        recipe: Any,
        load_from_experiment: str,
        model_loader: Optional[ModuleLoader] = None,
        encode_batch_size: int = 32,
        fabric_config: Optional[FabricConfiguration] = None,
    ) -> "PrepareSAETokens":
        """Factory method constructing PrepareSAETokens strictly from extraction parameters in recipe."""
        return cls.C(
            load_from_experiment=load_from_experiment,
            model_loader=model_loader or getattr(recipe, "model_loader", None),
            dataset_source=recipe.dataset_source,
            ettin_subsets=recipe.ettin_subsets,
            max_cached_tokens=recipe.max_cached_tokens,
            max_doc_length=recipe.max_doc_length,
            encode_batch_size=encode_batch_size,
            fabric_config=fabric_config or FabricConfiguration.C(),
        )

    def execute(self) -> None:
        fabric = self.fabric_config.get_fabric()
        fabric.launch()

        extractor = MICEPretrainedTokenExtractor(
            load_from_experiment=self.load_from_experiment,
            max_doc_length=self.max_doc_length,
            model_loader=self.model_loader,
            fabric=fabric,
        )
        d_model = extractor.d_model

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        bin_path = self.cache_dir / "tokens.bin"
        temp_bin = self.cache_dir / "tokens.bin.partial"
        manifest_path = self.cache_dir / "manifest.json"

        total_tokens = 0
        cap = self.max_cached_tokens

        logger.info(
            f"[PrepareSAETokens] Starting token extraction from '{self.load_from_experiment}' "
            f"(target cap: {cap:,} tokens, d_model: {d_model})"
        )

        batch_texts = []
        with tqdm(total=cap, desc="Caching SAE tokens", unit="tok") as pbar:
            with temp_bin.open("wb") as stream:
                for text in stream_document_texts(
                    dataset_source=self.dataset_source,
                    subsets=self.ettin_subsets,
                ):
                    batch_texts.append(text)
                    if len(batch_texts) >= self.encode_batch_size:
                        arrays = extractor.encode_batch(batch_texts)
                        batch_texts.clear()

                        for arr in arrays:
                            needed = cap - total_tokens
                            if len(arr) > needed:
                                arr = arr[:needed]

                            stream.write(arr.tobytes())
                            total_tokens += len(arr)
                            pbar.update(len(arr))

                            if total_tokens >= cap:
                                break

                    if total_tokens >= cap:
                        break

                # Flush any remaining texts if below cap
                if batch_texts and total_tokens < cap:
                    arrays = extractor.encode_batch(batch_texts)
                    for arr in arrays:
                        needed = cap - total_tokens
                        if len(arr) > needed:
                            arr = arr[:needed]
                        stream.write(arr.tobytes())
                        total_tokens += len(arr)
                        pbar.update(len(arr))
                        if total_tokens >= cap:
                            break

        temp_bin.replace(bin_path)

        manifest = {
            "d_model": d_model,
            "total_tokens": total_tokens,
            "max_cached_tokens": cap,
            "load_from_experiment": self.load_from_experiment,
            "dataset_source": self.dataset_source,
            "complete": True,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2))
        logger.info(
            f"[PrepareSAETokens] Successfully cached {total_tokens:,} tokens ({bin_path.stat().st_size / 1e9:.2f} GB) "
            f"to {bin_path}"
        )

    def __submit__(self, dep, add_action, **kwargs):
        manifest_file = self.cache_dir / "manifest.json"
        d_model = 768
        total_tokens = self.max_cached_tokens
        if manifest_file.exists():
            try:
                data = json.loads(manifest_file.read_text())
                d_model = data.get("d_model", d_model)
                total_tokens = data.get("total_tokens", total_tokens)
            except Exception as e:
                logger.warning(
                    f"[PrepareSAETokens.__submit__] Could not read manifest: {e}"
                )

        return dep(
            SAETokenCache.C(
                path=self.cache_dir,
                d_model=d_model,
                total_tokens=total_tokens,
            )
        )


class TrainSAE(Task):
    """Trains a Top-k Sparse Autoencoder on cached MICE token representations.

    Follows LightOn's exact training loop:
    - Atom initialization from token samples.
    - Centering bias b_dec initialized to the mean of the first token batch.
    - Top-k ReLU activation with unit-sphere decoder manifold projection.
    - AuxK dead latent recovery on residual error.
    - Cosine learning rate decay with linear warmup.
    """

    token_cache: Param[SAETokenCache]
    """Cached tokens to train on."""

    recipe: Param[SAERecipeTaskConfig]
    """Training recipe and hyperparameters."""

    output_dir: Meta[Path] = field(default_factory=PathGenerator("sae_output"))
    """Directory to store metrics, checkpoints, and final model weights."""

    weights_path: Meta[Path] = field(
        default_factory=PathGenerator("sae_output/final/sae.safetensors")
    )
    """Path to the final exported sae.safetensors weights file."""

    save_steps: Meta[int] = field(default=50000, ignore_default=True)
    """Checkpoint saving frequency in steps."""

    log_steps: Meta[int] = field(default=100, ignore_default=True)
    """Metric logging frequency in steps."""

    logpath: Meta[Path] = field(default_factory=PathGenerator("runs"))
    """Directory to store TensorBoard event logs."""

    fabric_config: Meta[FabricConfiguration] = field(
        default_factory=FabricConfiguration.C
    )
    """Fabric configuration for device management and precision."""

    def execute(self) -> None:
        devices_cfg = getattr(self.fabric_config, "devices", None)
        strategy_cfg = getattr(self.fabric_config, "strategy", None)
        is_ddp = isinstance(strategy_cfg, str) and "ddp" in strategy_cfg.lower()

        num_devices = 1
        if isinstance(devices_cfg, (list, tuple)):
            num_devices = len(devices_cfg)
        elif isinstance(devices_cfg, int):
            num_devices = devices_cfg
        elif isinstance(devices_cfg, str) and devices_cfg.isdigit():
            num_devices = int(devices_cfg)
        elif devices_cfg == "auto" and torch.cuda.is_available():
            num_devices = torch.cuda.device_count()

        if num_devices > 1 or is_ddp:
            logger.warning(
                f"[TrainSAE] Multiple devices ({devices_cfg}) or DDP strategy ({strategy_cfg}) detected: "
                "DDP not implemented; falling back to a single device."
            )
            import lightning as L

            fabric = L.Fabric(
                accelerator=self.fabric_config.accelerator,
                devices=1,
                strategy="auto",
                num_nodes=1,
                precision=self.fabric_config.precision,
            )
        else:
            fabric = self.fabric_config.get_fabric()

        fabric.launch()
        device = fabric.device

        self.logpath.mkdir(parents=True, exist_ok=True)
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(self.logpath)

        recipe = self.recipe
        torch.manual_seed(recipe.seed)

        cache = TokenCache(
            root=self.token_cache.path,
            d_model=self.token_cache.d_model,
            total_tokens=self.token_cache.total_tokens,
        )

        total_steps = (
            int(cache.total_tokens * recipe.schedule_token_fraction)
            // recipe.batch_size
            * recipe.epochs
        )
        if total_steps < 1:
            raise ValueError(
                f"Total training steps ({total_steps}) is < 1. Increase cached tokens or epochs."
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)

        features = recipe.sae.features if recipe.sae.features is not None else 32768
        k = recipe.sae.k if recipe.sae.k is not None else 32

        model = TopKSAE(
            d_model=cache.d_model,
            features=features,
            k=k,
            aux_k=recipe.aux_k,
            aux_coef=recipe.aux_coef,
            dead_steps=recipe.dead_steps,
            balance_weight=recipe.balance_weight,
            balance_temperature=recipe.balance_temperature,
            seed=recipe.seed,
        ).to(device)

        # 1. Initialize dictionary atoms from sampled tokens
        logger.info(
            f"[TrainSAE] Sampling {features * 2} tokens to initialize dictionary atoms..."
        )
        init_tokens = cache.sample_tokens(features * 2, rng=random.Random(recipe.seed))
        model.initialize(init_tokens, rng=random.Random(recipe.seed))

        # 2. Setup streaming batcher
        batcher = TokenBatches(
            token_cache=cache,
            batch_size=recipe.batch_size,
            device=device,
            seed=recipe.seed,
        )

        # 3. Initialize b_dec with the mean of the first token batch (LightOn recipe)
        first_batch = next(batcher)
        batch_mean = first_batch.mean(dim=0)
        with torch.no_grad():
            model.b_dec.copy_(batch_mean)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=recipe.lr,
            weight_decay=recipe.weight_decay,
            betas=(recipe.adam_beta1, recipe.adam_beta2),
            eps=recipe.adam_epsilon,
        )

        warmup_steps = max(1, int(total_steps * recipe.warmup_ratio))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(
                max(1, total_steps - warmup_steps)
            )
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        logger.info(
            f"[TrainSAE] Beginning pretraining: {total_steps:,} total updates across "
            f"{recipe.epochs} epochs (batch_size={recipe.batch_size}, lr={recipe.lr}, warmup={warmup_steps}, "
            f"precision={self.fabric_config.precision}, device={device})"
        )

        # 4. Pretraining Loop
        pending_batch: Optional[torch.Tensor] = first_batch
        with tqdm(total=total_steps, desc="Training SAE", unit="step") as pbar:
            for step in range(total_steps):
                x = pending_batch if pending_batch is not None else next(batcher)
                pending_batch = None

                optimizer.zero_grad(set_to_none=True)

                with fabric.autocast():
                    loss, recon, values, indices, mse, aux, balance = model(x)

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"[TrainSAE] Non-finite loss at step {step}: {loss.item()}"
                    )

                loss.backward()

                # Orthogonalize decoder gradients to stay on unit sphere
                model.project_decoder_gradient()

                optimizer.step()
                scheduler.step()

                # Re-normalize decoder atoms and update firing counters
                model.after_step(values, indices)

                # Metric logging: periodic log_steps and final step
                if (
                    step == 0
                    or (step + 1) % self.log_steps == 0
                    or (step + 1) == total_steps
                ):
                    with torch.no_grad():
                        moments = torch.cat(
                            [
                                x.sum(0),
                                x.square().sum(0),
                                (recon.float() - x).square().sum().view(1),
                                torch.stack([loss.detach(), mse, aux, balance]),
                            ]
                        )

                        d = cache.d_model
                        variance = (
                            moments[d : 2 * d]
                            - moments[:d].square() / recipe.batch_size
                        ).sum()
                        fvu = float(moments[2 * d] / variance.clamp_min(1e-12))
                        dead_pct = float(
                            (model.steps_since_fired > recipe.dead_steps).float().mean()
                            * 100
                        )
                        current_lr = scheduler.get_last_lr()[0]

                        # Sparsity & Rate-Distortion Metrics
                        l0_mean = float((values > 0).float().sum(dim=-1).mean().item())

                        pos_values = values.clamp_min(0.0)
                        val_sums = pos_values.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                        val_cumsum = pos_values.cumsum(dim=-1)
                        normed_cumsum = val_cumsum / val_sums

                        k90 = float(
                            (normed_cumsum < 0.90)
                            .sum(dim=-1)
                            .float()
                            .add(1.0)
                            .clamp_max(float(model.k))
                            .mean()
                            .item()
                        )
                        k95 = float(
                            (normed_cumsum < 0.95)
                            .sum(dim=-1)
                            .float()
                            .add(1.0)
                            .clamp_max(float(model.k))
                            .mean()
                            .item()
                        )

                        probs = (pos_values / val_sums).clamp_min(1e-12)
                        entropy = -(probs * probs.log()).sum(dim=-1).mean()
                        effective_dims = float(entropy.exp().item())

                        terms = values.unsqueeze(-1) * model.W_dec[indices]
                        cum_recon = terms.cumsum(dim=1) + model.b_dec

                        var_denom = variance.clamp_min(1e-12)
                        cutoffs = sorted(
                            set(
                                [c for c in [1, 2, 4, 8, 16, 32, 64] if c < model.k]
                                + [model.k]
                            )
                        )
                        truncated_fvu = {}
                        for c in cutoffs:
                            recon_c = cum_recon[:, c - 1]
                            res_sq = (recon_c.float() - x.float()).square().sum()
                            truncated_fvu[f"fvu_k{c}"] = float(res_sq / var_denom)

                        metrics = {
                            "step": step + 1,
                            "tokens_seen": (step + 1) * recipe.batch_size,
                            "loss": float(moments[-4]),
                            "mse": float(moments[-3]),
                            "aux": float(moments[-2]),
                            "balance": float(moments[-1]),
                            "fvu": fvu,
                            "dead_latents_pct": dead_pct,
                            "l0": l0_mean,
                            "k90": k90,
                            "k95": k95,
                            "effective_dims": effective_dims,
                            **truncated_fvu,
                            "lr": current_lr,
                        }

                    with (self.output_dir / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps(metrics) + "\n")
                    if writer is not None:
                        writer.add_scalar("loss/total", metrics["loss"], step + 1)
                        writer.add_scalar("loss/mse", metrics["mse"], step + 1)
                        writer.add_scalar("loss/aux", metrics["aux"], step + 1)
                        writer.add_scalar("loss/balance", metrics["balance"], step + 1)
                        writer.add_scalar("sae/fvu", metrics["fvu"], step + 1)
                        writer.add_scalar(
                            "sae/dead_latents_pct",
                            metrics["dead_latents_pct"],
                            step + 1,
                        )
                        writer.add_scalar("sae/sparsity/l0", l0_mean, step + 1)
                        writer.add_scalar("sae/sparsity/k90", k90, step + 1)
                        writer.add_scalar("sae/sparsity/k95", k95, step + 1)
                        writer.add_scalar(
                            "sae/sparsity/effective_dims", effective_dims, step + 1
                        )
                        for c_key, fvu_c in truncated_fvu.items():
                            writer.add_scalar(
                                f"sae/rate_distortion/{c_key}", fvu_c, step + 1
                            )
                        writer.add_scalar("optim/lr", metrics["lr"], step + 1)

                    pbar.set_postfix(
                        {
                            "fvu": f"{fvu:.4f}",
                            "k90": f"{k90:.1f}",
                            "dead": f"{dead_pct:.1f}%",
                        },
                        refresh=False,
                    )

                pbar.update(1)

                if (step + 1) % self.save_steps == 0 and (step + 1) != total_steps:
                    ckpt_dir = self.output_dir / f"checkpoint-{step + 1}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    model.save_bottleneck_state(ckpt_dir / "sae.safetensors")

        # 5. Save final checkpoint and configuration
        final_dir = self.output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        model.save_bottleneck_state(final_dir / "sae.safetensors")

        config_dict = {
            "features": features,
            "k": k,
            "d_model": cache.d_model,
            "load_from_experiment": recipe.load_from_experiment,
            "steps": total_steps,
        }
        (final_dir / "config.json").write_text(json.dumps(config_dict, indent=2))
        logger.info(f"[TrainSAE] Saved final trained weights to {final_dir}")

        if writer is not None:
            writer.flush()
            writer.close()
