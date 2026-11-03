"""Experimaestro Tasks for token extraction and Sparse Autoencoder training."""

import json
import logging
import math
import os
from pathlib import Path
import random
from typing import Optional

import torch
import torch.distributed as dist
from experimaestro import Config, Meta, Param, PathGenerator, Task, field
from xpm_torch.configuration import FabricConfiguration

from MICE.sae.config import SAERecipeConfig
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

    recipe: Param[SAERecipeConfig]
    """Configuration used during extraction."""

    d_model: Param[int]
    """Hidden dimension of the extracted tokens."""

    total_tokens: Param[int]
    """Total number of cached token representations."""


class PrepareSAETokens(Task):
    """Extracts and writes document representations from a pretrained MICE model to disk.

    Enforces strict token limits (recipe.max_cached_tokens) to prevent disk explosion
    while ensuring reproducible representation spaces.
    """

    recipe: Param[SAERecipeConfig]
    """Extraction recipe specifying the source model and dataset."""

    encode_batch_size: Meta[int] = field(default=32, ignore_default=True)
    """Document batch size for inference through the pretrained MICE bottom layers."""

    cache_dir: Meta[Path] = field(default_factory=PathGenerator("token_cache"))
    """Output directory for tokens.bin and manifest.json."""

    fabric_config: Meta[FabricConfiguration] = field(
        default_factory=FabricConfiguration.C
    )
    """Fabric configuration for device management and mixed-precision inference."""

    def execute(self) -> None:
        fabric = self.fabric_config.get_fabric()
        fabric.launch()

        extractor = MICEPretrainedTokenExtractor(self.recipe, fabric=fabric)
        d_model = extractor.d_model

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        bin_path = self.cache_dir / "tokens.bin"
        temp_bin = self.cache_dir / "tokens.bin.partial"
        manifest_path = self.cache_dir / "manifest.json"

        total_tokens = 0
        cap = self.recipe.max_cached_tokens

        logger.info(
            f"[PrepareSAETokens] Starting token extraction from '{self.recipe.model_source}' "
            f"(target cap: {cap:,} tokens, d_model: {d_model})"
        )

        batch_texts = []
        with temp_bin.open("wb") as stream:
            for text in stream_document_texts(
                dataset_source=self.recipe.dataset_source,
                subsets=self.recipe.ettin_subsets,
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
                    if total_tokens >= cap:
                        break

        temp_bin.replace(bin_path)

        manifest = {
            "d_model": d_model,
            "total_tokens": total_tokens,
            "max_cached_tokens": cap,
            "model_source": self.recipe.model_source,
            "dataset_source": self.recipe.dataset_source,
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
        total_tokens = self.recipe.max_cached_tokens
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
                recipe=self.recipe,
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

    recipe: Param[SAERecipeConfig]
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
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        devices_cfg = getattr(self.fabric_config, "devices", None)
        num_devices = 1
        if isinstance(devices_cfg, (list, tuple)):
            num_devices = len(devices_cfg)
        elif isinstance(devices_cfg, int):
            num_devices = devices_cfg
        elif isinstance(devices_cfg, str) and devices_cfg.isdigit():
            num_devices = int(devices_cfg)
        elif devices_cfg == "auto" and torch.cuda.is_available():
            num_devices = torch.cuda.device_count()

        if world_size > 1 or num_devices > 1:
            logger.warning(
                f"[TrainSAE] Multiple devices detected (world_size={world_size}, devices={devices_cfg}). "
                "Multi-device / DDP training is not currently supported for TrainSAE; using single device."
            )

        is_bf16 = (
            self.fabric_config.precision is not None
            and "bf16" in str(self.fabric_config.precision).lower()
        )

        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))

        device = (
            torch.device("cuda", local_rank)
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        if device.type == "cuda":
            torch.cuda.set_device(device)

        if world_size > 1 and not dist.is_initialized():
            dist.init_process_group(
                "nccl" if device.type == "cuda" else "gloo",
                device_id=device if device.type == "cuda" else None,
            )

        writer = None
        if rank == 0:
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
        if rank == 0:
            init_tokens = cache.sample_tokens(
                features * 2, rng=random.Random(recipe.seed)
            )
            model.initialize(init_tokens, rng=random.Random(recipe.seed))

        if world_size > 1:
            # Broadcast initialized weights to all ranks
            for p in model.parameters():
                dist.broadcast(p.data, src=0)

        # 2. Setup streaming batcher
        batcher = TokenBatches(
            token_cache=cache,
            batch_size=recipe.batch_size,
            device=device,
            rank=rank,
            world_size=world_size,
            seed=recipe.seed,
        )

        # 3. Initialize b_dec with the mean of the first token batch (LightOn recipe)
        first_batch = next(batcher)
        batch_mean = first_batch.mean(dim=0)
        if world_size > 1:
            dist.all_reduce(batch_mean)
            batch_mean /= world_size
        with torch.no_grad():
            model.b_dec.copy_(batch_mean)

        wrapped_model = (
            torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
            )
            if world_size > 1
            else model
        )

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

        if rank == 0:
            logger.info(
                f"[TrainSAE] Beginning pretraining: {total_steps:,} total updates across "
                f"{recipe.epochs} epochs (batch_size={recipe.batch_size}, lr={recipe.lr}, warmup={warmup_steps})"
            )

        # 4. Pretraining Loop
        pending_batch: Optional[torch.Tensor] = first_batch
        for step in range(total_steps):
            x = pending_batch if pending_batch is not None else next(batcher)
            pending_batch = None

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=is_bf16 and device.type == "cuda",
            ):
                loss, recon, values, indices, mse, aux, balance = wrapped_model(x)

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

            # Metric logging
            if (step + 1) % self.log_steps == 0 or (step + 1) == total_steps:
                with torch.no_grad():
                    moments = torch.cat(
                        [
                            x.sum(0),
                            x.square().sum(0),
                            (recon.float() - x).square().sum().view(1),
                            torch.stack([loss.detach(), mse, aux, balance]),
                        ]
                    )
                    if world_size > 1:
                        dist.all_reduce(moments)

                    d = cache.d_model
                    variance = (
                        moments[d : 2 * d] - moments[:d].square() / recipe.batch_size
                    ).sum()
                    fvu = float(moments[2 * d] / variance.clamp_min(1e-12))
                    dead_pct = float(
                        (model.steps_since_fired > recipe.dead_steps).float().mean()
                        * 100
                    )
                    current_lr = scheduler.get_last_lr()[0]

                    metrics = {
                        "step": step + 1,
                        "tokens_seen": (step + 1) * recipe.batch_size,
                        "loss": float(moments[-4] / world_size),
                        "mse": float(moments[-3] / world_size),
                        "aux": float(moments[-2] / world_size),
                        "balance": float(moments[-1] / world_size),
                        "fvu": fvu,
                        "dead_latents_pct": dead_pct,
                        "lr": current_lr,
                    }

                if rank == 0:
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
                        writer.add_scalar("optim/lr", metrics["lr"], step + 1)
                    logger.info(
                        f"Step {step + 1:6d}/{total_steps} | Loss: {metrics['loss']:.4f} | "
                        f"MSE: {metrics['mse']:.4f} | FVU: {fvu:.4f} | Dead: {dead_pct:.1f}% | LR: {current_lr:.2e}"
                    )

            if (
                (step + 1) % self.save_steps == 0
                and (step + 1) != total_steps
                and rank == 0
            ):
                ckpt_dir = self.output_dir / f"checkpoint-{step + 1}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_bottleneck_state(ckpt_dir / "sae.safetensors")

        # 5. Save final checkpoint and configuration
        if rank == 0:
            final_dir = self.output_dir / "final"
            final_dir.mkdir(parents=True, exist_ok=True)
            model.save_bottleneck_state(final_dir / "sae.safetensors")

            config_dict = {
                "features": features,
                "k": k,
                "d_model": cache.d_model,
                "model_source": recipe.model_source,
                "steps": total_steps,
            }
            (final_dir / "config.json").write_text(json.dumps(config_dict, indent=2))
            logger.info(f"[TrainSAE] Saved final trained weights to {final_dir}")

            if writer is not None:
                writer.flush()
                writer.close()

        if world_size > 1:
            dist.barrier()
