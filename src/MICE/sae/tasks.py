"""Experimaestro Tasks for token extraction and Sparse Autoencoder training."""

from contextlib import nullcontext
import json
import logging
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from experimaestro import Config, Meta, Param, PathGenerator, Task, field, tqdm
from xpm_torch import ModuleLoader
from xpm_torch.configuration import FabricConfiguration

from MICE.sae.config import SAERecipeTaskConfig, default_hierarchical_cutoffs
from MICE.sae.data import (
    MICEPretrainedTokenExtractor,
    TokenBatches,
    TokenCache,
    stream_document_texts,
)
from MICE.sae.model import BinaryTopKSAE, TopKSAE

logger = logging.getLogger("mice.sae.tasks")


def parse_k_schedule(
    schedule_str: Optional[str],
) -> Optional[List[tuple[float, int]]]:
    """Parses a comma-separated schedule of progress_fraction:k (e.g. '0.0:16,0.1:8,0.2:4')."""
    if not schedule_str:
        return None
    entries = []
    for part in schedule_str.split(","):
        part = part.strip()
        if not part:
            continue
        frac_str, k_str = part.split(":")
        entries.append((float(frac_str), int(k_str)))
    return sorted(entries, key=lambda x: x[0])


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


@torch.no_grad()
def evaluate_sae_on_tokens(
    model: TopKSAE,
    val_tokens: torch.Tensor,
    batch_size: int,
    device: torch.device,
    fabric: Optional[Any] = None,
) -> Dict[str, float]:
    """Evaluates SAE reconstruction MSE, cosine similarity, effective dimension, and sparsity on held-out tokens."""
    model.eval()

    total_samples = len(val_tokens)
    if total_samples == 0:
        model.train()
        return {}

    sum_token_sq_err = 0.0
    sum_cos_sim = 0.0
    sum_l0 = 0.0
    sum_k90 = 0.0
    sum_k95 = 0.0
    sum_entropy = 0.0
    sum_loss = 0.0
    sum_coord_mse = 0.0
    sum_aux = 0.0
    sum_balance = 0.0

    sum_x = torch.zeros(model.d_model, device=device, dtype=torch.float32)
    sum_x_sq = torch.zeros(model.d_model, device=device, dtype=torch.float32)
    active_latents = torch.zeros(model.features, dtype=torch.bool, device=device)

    autocast_ctx = fabric.autocast() if fabric is not None else nullcontext()

    for start in range(0, total_samples, batch_size):
        end = min(start + batch_size, total_samples)
        x = val_tokens[start:end].to(device).float()
        n_batch = x.size(0)

        sum_x += x.sum(dim=0, dtype=torch.float32)
        sum_x_sq += x.square().sum(dim=0, dtype=torch.float32)

        with autocast_ctx:
            loss, recon, values, indices, mse, aux, balance = model(x)

        # 1. Reconstruction MSE:
        # Per-token squared error: sum over d_model
        diff = recon.float() - x.float()
        token_sq_err = diff.square().sum(dim=-1)
        sum_token_sq_err += float(token_sq_err.sum().item())

        # 2. Cosine Similarity
        cos = F.cosine_similarity(recon.float(), x.float(), dim=-1, eps=1e-8)
        sum_cos_sim += float(cos.sum().item())

        # 3. Effective Dimension & Sparsity
        pos_values = values.clamp_min(0.0)
        val_sums = pos_values.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        probs = (pos_values / val_sums).clamp_min(1e-12)
        batch_entropy = -(probs * probs.log()).sum(dim=-1)
        sum_entropy += float(batch_entropy.sum().item())

        l0 = (values > 0).float().sum(dim=-1)
        sum_l0 += float(l0.sum().item())

        val_cumsum = pos_values.cumsum(dim=-1)
        normed_cumsum = val_cumsum / val_sums
        k90 = (
            (normed_cumsum < 0.90)
            .sum(dim=-1)
            .float()
            .add(1.0)
            .clamp_max(float(model.k))
        )
        k95 = (
            (normed_cumsum < 0.95)
            .sum(dim=-1)
            .float()
            .add(1.0)
            .clamp_max(float(model.k))
        )
        sum_k90 += float(k90.sum().item())
        sum_k95 += float(k95.sum().item())

        # Latent activity on validation set
        if (values > 0).any():
            active_latents[indices[values > 0]] = True

        sum_loss += float(loss.item()) * n_batch
        sum_coord_mse += float(mse.item()) * n_batch
        sum_aux += float(aux.item()) * n_batch
        sum_balance += float(balance.item()) * n_batch

    model.train()

    mean_token_mse = sum_token_sq_err / total_samples
    mean_cos_sim = sum_cos_sim / total_samples
    mean_entropy = sum_entropy / total_samples
    effective_dims = math.exp(mean_entropy)
    mean_l0 = sum_l0 / total_samples
    mean_k90 = sum_k90 / total_samples
    mean_k95 = sum_k95 / total_samples

    mean_x = sum_x / total_samples
    mean_var = (sum_x_sq / total_samples - mean_x.square()).sum().item()
    var_total = max(mean_var * total_samples, 1e-12)
    fvu = sum_token_sq_err / var_total
    r2 = 1.0 - fvu

    dead_pct = float((~active_latents).float().mean().item() * 100.0)

    return {
        "mse": float(mean_token_mse),
        "loss_mse": float(sum_coord_mse / total_samples),
        "cos_sim": float(mean_cos_sim),
        "effective_dims": float(effective_dims),
        "fvu": float(fvu),
        "r2": float(r2),
        "l0": float(mean_l0),
        "k90": float(mean_k90),
        "k95": float(mean_k95),
        "loss_total": float(sum_loss / total_samples),
        "loss_aux": float(sum_aux / total_samples),
        "loss_balance": float(sum_balance / total_samples),
        "dead_latents_pct": float(dead_pct),
    }


def _log_val_metrics(
    step: int,
    metrics: Dict[str, float],
    writer: Optional[Any],
    output_dir: Path,
) -> None:
    """Logs validation metrics to TensorBoard and jsonl files."""
    if writer is not None:
        writer.add_scalar("val/mse", metrics["mse"], step)
        writer.add_scalar("val/loss_mse", metrics["loss_mse"], step)
        writer.add_scalar("val/cos_sim", metrics["cos_sim"], step)
        writer.add_scalar("val/effective_dims", metrics["effective_dims"], step)
        writer.add_scalar("val/fvu", metrics["fvu"], step)
        writer.add_scalar("val/r2", metrics["r2"], step)
        writer.add_scalar("val/l0", metrics["l0"], step)
        writer.add_scalar("val/k90", metrics["k90"], step)
        writer.add_scalar("val/k95", metrics["k95"], step)
        writer.add_scalar("val/loss_total", metrics["loss_total"], step)
        writer.add_scalar("val/loss_aux", metrics["loss_aux"], step)
        writer.add_scalar("val/loss_balance", metrics["loss_balance"], step)
        writer.add_scalar("val/dead_latents_pct", metrics["dead_latents_pct"], step)

    record = {"step": step, "split": "val", **metrics}
    with (output_dir / "val_metrics.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    with (output_dir / "metrics.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")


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

        val_tokens_cfg = recipe.val_tokens
        if recipe.val_ratio is not None and recipe.val_ratio > 0.0:
            val_count = int(cache.total_tokens * recipe.val_ratio)
        else:
            val_count = val_tokens_cfg

        # Ensure val_count does not exceed 20% of total cached tokens
        max_allowed_val = max(0, int(cache.total_tokens * 0.2))
        if val_count > max_allowed_val:
            logger.warning(
                f"[TrainSAE] Requested val_tokens ({val_count:,}) exceeds 20% of cache ({max_allowed_val:,}). "
                f"Capping validation tokens to {max_allowed_val:,}."
            )
            val_count = max_allowed_val

        has_val = val_count > 0 and recipe.val_steps > 0
        train_tokens = cache.total_tokens - val_count if has_val else cache.total_tokens

        if has_val:
            logger.info(
                f"[TrainSAE] Reserving {val_count:,} held-out validation tokens ({recipe.val_strategy} split). "
                f"Training on {train_tokens:,} tokens."
            )
            val_tensor = cache.get_validation_tokens(
                val_tokens=val_count,
                strategy=recipe.val_strategy,
                seed=recipe.seed,
            )
        else:
            val_tensor = None

        if recipe.epochs < 0:
            raise ValueError(
                f"recipe.epochs ({recipe.epochs}) must be >= 0."
            )
        total_steps = (
            int(train_tokens * recipe.schedule_token_fraction)
            // recipe.batch_size
            * recipe.epochs
        )
        if recipe.epochs > 0 and total_steps < 1:
            raise ValueError(
                f"Total training steps ({total_steps}) is < 1. Increase cached tokens or epochs."
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)

        features = recipe.sae.features if recipe.sae.features is not None else 32768
        k = recipe.sae.k if recipe.sae.k is not None else 32
        is_binary = recipe.sae.binary

        hierarchical_cutoffs = None
        if recipe.hierarchical:
            hierarchical_cutoffs = (
                recipe.hierarchical_cutoffs
                or default_hierarchical_cutoffs(k, binary=is_binary)
            )
            logger.info(
                f"[TrainSAE] Hierarchical reconstruction loss enabled with cutoffs={hierarchical_cutoffs} (mode={recipe.hierarchical_mode})"
            )

        if is_binary:
            model = BinaryTopKSAE(
                d_model=cache.d_model,
                features=features,
                k=k,
                aux_k=recipe.aux_k,
                aux_coef=recipe.aux_coef,
                scale_coef=recipe.scale_coef,
                dead_steps=recipe.dead_steps,
                tau_init=recipe.tau_init,
                tau_max=recipe.tau_max,
                clamp_b_enc=recipe.clamp_b_enc,
                seed=recipe.seed,
                hierarchical_cutoffs=hierarchical_cutoffs,
                hierarchical_mode=recipe.hierarchical_mode,
                hierarchical_weights=recipe.hierarchical_weights,
                detached_norm_ste=recipe.detached_norm_ste,
            ).to(device)
        else:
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
                normalize_reconstruction=recipe.sae.normalize_reconstruction
                if recipe.sae is not None
                else False,
                hierarchical_cutoffs=hierarchical_cutoffs,
                hierarchical_mode=recipe.hierarchical_mode,
            ).to(device)

        # 1. Initialize dictionary atoms from sampled training tokens
        logger.info(
            f"[TrainSAE] Sampling {features * 2} tokens to initialize dictionary atoms..."
        )
        init_tokens = cache.sample_tokens(
            features * 2, rng=random.Random(recipe.seed), max_index=train_tokens
        )
        model.initialize(init_tokens, rng=random.Random(recipe.seed))

        # 2. Setup streaming batcher strictly over training tokens
        batcher = TokenBatches(
            token_cache=cache,
            batch_size=recipe.batch_size,
            buffer_tokens=recipe.buffer_tokens,
            device=device,
            seed=recipe.seed,
            max_tokens=train_tokens,
        )

        # 3. Initialize b_dec with the mean of the first token batch (LightOn recipe)
        first_batch = next(batcher)
        if isinstance(model, TopKSAE):
            batch_mean = first_batch.mean(dim=0)
            with torch.no_grad():
                model.b_dec.copy_(batch_mean)

        k_schedule = parse_k_schedule(recipe.k_schedule)
        if k_schedule:
            logger.info(
                f"[TrainSAE] Using progressive k-annealing schedule: {k_schedule}"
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

        logger.info(
            f"[TrainSAE] Beginning pretraining: {total_steps:,} total updates across "
            f"{recipe.epochs} epochs (batch_size={recipe.batch_size}, lr={recipe.lr}, warmup={warmup_steps}, "
            f"precision={self.fabric_config.precision}, device={device})"
        )

        best_val_fvu = float("inf")
        best_step = 0

        # Initial validation baseline at step 0
        if has_val and val_tensor is not None:
            logger.info("[TrainSAE] Running initial validation baseline at step 0...")
            init_val_metrics = evaluate_sae_on_tokens(
                model=model,
                val_tokens=val_tensor,
                batch_size=recipe.val_batch_size,
                device=device,
                fabric=fabric,
            )
            _log_val_metrics(0, init_val_metrics, writer, self.output_dir)
            logger.info(
                f"[TrainSAE] Initial Baseline (Step 0): "
                f"MSE={init_val_metrics['mse']:.4f}, "
                f"CosSim={init_val_metrics['cos_sim']:.4f}, "
                f"EffDims={init_val_metrics['effective_dims']:.2f}, "
                f"FVU={init_val_metrics['fvu']:.4f}"
            )
            if total_steps == 0:
                best_val_fvu = init_val_metrics["fvu"]
                best_step = 0
                best_dir = self.output_dir / "checkpoint-best"
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_bottleneck_state(best_dir / "sae.safetensors")
                with (best_dir / "val_metrics.json").open("w") as f:
                    json.dump({"step": 0, **init_val_metrics}, f, indent=2)

        if total_steps == 0:
            logger.info(
                "[TrainSAE] epochs=0 (data-driven init only); skipping pretraining loop."
            )

        # 4. Pretraining Loop
        pending_batch: Optional[torch.Tensor] = first_batch
        with tqdm(
            total=total_steps,
            desc="Training SAE",
            unit="step",
            disable=(total_steps == 0),
        ) as pbar:
            for step in range(total_steps):
                if k_schedule:
                    progress = float(step) / float(max(1, total_steps))
                    curr_k = k_schedule[0][1]
                    for thresh, sched_k in k_schedule:
                        if progress >= thresh:
                            curr_k = sched_k
                    model.k = curr_k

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
                        b_dec_term = model.b_dec if isinstance(model, TopKSAE) else 0.0
                        cum_recon = terms.cumsum(dim=1) + b_dec_term
                        if is_binary:
                            cum_recon = F.normalize(cum_recon, p=2, dim=-1, eps=1e-8)
                        elif getattr(model, "normalize_reconstruction", False):
                            cum_recon = F.normalize(cum_recon, dim=-1, eps=1e-12)

                        var_denom = variance.clamp_min(1e-12)
                        cutoffs = sorted(
                            set(
                                [c for c in [1, 2, 4, 8, 16, 32, 64] if c < model.k]
                                + [model.k]
                            )
                        )
                        truncated_fvu = {}
                        truncated_mse = {}
                        for c in cutoffs:
                            recon_c = cum_recon[:, c - 1]
                            diff_sq = (recon_c.float() - x.float()).square()
                            res_sq = diff_sq.sum()
                            truncated_fvu[f"fvu_k{c}"] = float(res_sq / var_denom)
                            hier_cutoffs = getattr(model, "hierarchical_cutoffs", None)
                            if hier_cutoffs and c in hier_cutoffs:
                                truncated_mse[f"mse_k{c}"] = float(
                                    diff_sq.mean().item()
                                )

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
                            **truncated_mse,
                            "lr": current_lr,
                        }

                        if is_binary:
                            cos_sim = float(
                                F.cosine_similarity(
                                    recon.float(), x.float(), dim=-1, eps=1e-8
                                )
                                .mean()
                                .item()
                            )
                            gate_mean = float(values.mean().item())
                            gate_min = float(values.min().item())
                            gate_max = float(values.max().item())
                            dec_norms = model.W_dec.norm(dim=-1)
                            norm_mean = float(dec_norms.mean().item())
                            norm_std = float(dec_norms.std().item())
                            norm_min = float(dec_norms.min().item())
                            norm_max = float(dec_norms.max().item())

                            if model.k >= 2:
                                sub_k = min(model.k, indices.size(-1))
                                sub_idx = indices[: min(256, indices.size(0)), :sub_k]
                                sub_atoms = F.normalize(
                                    model.W_dec[sub_idx], p=2, dim=-1
                                )
                                sim_mat = torch.bmm(
                                    sub_atoms, sub_atoms.transpose(1, 2)
                                )
                                triu_idx = torch.triu_indices(
                                    sub_k, sub_k, offset=1, device=device
                                )
                                redundancy = float(
                                    sim_mat[:, triu_idx[0], triu_idx[1]].mean().item()
                                )
                            else:
                                redundancy = 0.0

                            metrics.update(
                                {
                                    "cos_sim": cos_sim,
                                    "gate_mean": gate_mean,
                                    "gate_min": gate_min,
                                    "gate_max": gate_max,
                                    "norms_mean": norm_mean,
                                    "norms_std": norm_std,
                                    "norms_min": norm_min,
                                    "norms_max": norm_max,
                                    "redundancy": redundancy,
                                    "current_k": model.k,
                                }
                            )

                    with (self.output_dir / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps(metrics) + "\n")
                    if writer is not None:
                        writer.add_scalar("loss/total", metrics["loss"], step + 1)
                        writer.add_scalar("loss/mse", metrics["mse"], step + 1)
                        writer.add_scalar("loss/aux", metrics["aux"], step + 1)
                        if is_binary:
                            writer.add_scalar(
                                "loss/scale", metrics["balance"], step + 1
                            )
                            writer.add_scalar("sae/cosine_sim", cos_sim, step + 1)
                            writer.add_scalar("sae/gate/mean", gate_mean, step + 1)
                            writer.add_scalar("sae/gate/min", gate_min, step + 1)
                            writer.add_scalar("sae/gate/max", gate_max, step + 1)
                            writer.add_scalar("sae/norms/mean", norm_mean, step + 1)
                            if hasattr(writer, "add_histogram"):
                                writer.add_histogram(
                                    "sae/norms", dec_norms.detach().cpu(), step + 1
                                )
                            writer.add_scalar(
                                "sae/intra_token_redundancy", redundancy, step + 1
                            )
                            writer.add_scalar("sae/current_k", model.k, step + 1)
                        else:
                            writer.add_scalar(
                                "loss/balance", metrics["balance"], step + 1
                            )
                        for c_key, mse_c in truncated_mse.items():
                            writer.add_scalar(f"loss/{c_key}", mse_c, step + 1)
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

                    if is_binary:
                        pbar.set_postfix(
                            {
                                "cos": f"{cos_sim:.4f}",
                                "k": f"{model.k}",
                                "fvu": f"{fvu:.4f}",
                                "dead": f"{dead_pct:.1f}%",
                            },
                            refresh=False,
                        )
                    else:
                        pbar.set_postfix(
                            {
                                "fvu": f"{fvu:.4f}",
                                "k90": f"{k90:.1f}",
                                "dead": f"{dead_pct:.1f}%",
                            },
                            refresh=False,
                        )

                # In-training validation on held-out test tokens
                if (
                    has_val
                    and val_tensor is not None
                    and (
                        (step + 1) % recipe.val_steps == 0 or (step + 1) == total_steps
                    )
                ):
                    val_metrics = evaluate_sae_on_tokens(
                        model=model,
                        val_tokens=val_tensor,
                        batch_size=recipe.val_batch_size,
                        device=device,
                        fabric=fabric,
                    )
                    _log_val_metrics(step + 1, val_metrics, writer, self.output_dir)
                    logger.info(
                        f"[TrainSAE] Validation @ step {step + 1}/{total_steps}: "
                        f"MSE={val_metrics['mse']:.4f}, "
                        f"CosSim={val_metrics['cos_sim']:.4f}, "
                        f"EffDims={val_metrics['effective_dims']:.2f}, "
                        f"FVU={val_metrics['fvu']:.4f}, "
                        f"L0={val_metrics['l0']:.1f}"
                    )
                    if val_metrics["fvu"] < best_val_fvu:
                        best_val_fvu = val_metrics["fvu"]
                        best_step = step + 1
                        best_dir = self.output_dir / "checkpoint-best"
                        best_dir.mkdir(parents=True, exist_ok=True)
                        model.save_bottleneck_state(best_dir / "sae.safetensors")
                        with (best_dir / "val_metrics.json").open("w") as f:
                            json.dump({"step": best_step, **val_metrics}, f, indent=2)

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
            "binary": is_binary,
            "load_from_experiment": recipe.load_from_experiment,
            "steps": total_steps,
            "val_tokens": val_count if has_val else 0,
            "best_val_step": best_step if has_val else None,
            "best_val_fvu": best_val_fvu if has_val else None,
        }
        (final_dir / "config.json").write_text(json.dumps(config_dict, indent=2))
        logger.info(f"[TrainSAE] Saved final trained weights to {final_dir}")

        if writer is not None:
            writer.flush()
            writer.close()
