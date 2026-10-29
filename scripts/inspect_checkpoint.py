#!/usr/bin/env python3
"""Inspect and validate a training checkpoint directory for proper state serialization and elastic resumption readiness."""

import argparse
import json
import sys
from pathlib import Path
import torch


def inspect_checkpoint(checkpoint_dir: Path) -> bool:
    print(f"\n{'='*70}")
    print(f" Inspecting Checkpoint: {checkpoint_dir.resolve()}")
    print(f"{'='*70}")

    if not checkpoint_dir.is_dir():
        print(f"❌ Error: {checkpoint_dir} is not a directory.")
        return False

    is_healthy = True

    # 1. info.json
    info_path = checkpoint_dir / "info.json"
    if not info_path.exists():
        print("❌ [info.json] MISSING!")
        is_healthy = False
        info = {}
    else:
        try:
            with info_path.open("r") as f:
                info = json.load(f)
            epoch = info.get("epoch", "<unknown>")
            steps = info.get("steps", "<unknown>")
            print(f"✅ [info.json] Epoch: {epoch} | Steps: {steps}")
        except Exception as e:
            print(f"❌ [info.json] Invalid JSON: {e}")
            is_healthy = False
            info = {}

    # 2. Model weights
    model_dir = checkpoint_dir / "model"
    model_pth = checkpoint_dir / "model.pth"
    if model_dir.is_dir():
        safetensors_files = list(model_dir.glob("*.safetensors"))
        bin_files = list(model_dir.glob("*.bin"))
        files = safetensors_files + bin_files
        if files:
            file_summaries = [f"{f.name} ({f.stat().st_size / (1024*1024):.1f} MB)" for f in files]
            print(f"✅ [model/] Directory exists with weights: {', '.join(file_summaries)}")
        else:
            print("⚠️ [model/] Directory exists but contains no .safetensors or .bin weights!")
            is_healthy = False
    elif model_pth.exists():
        print(f"✅ [model.pth] Legacy weight file exists ({model_pth.stat().st_size / (1024*1024):.1f} MB)")
    else:
        print("❌ [model] Neither model/ nor model.pth found!")
        is_healthy = False

    # 3. optimizer.pth
    opt_path = checkpoint_dir / "optimizer.pth"
    if not opt_path.exists():
        print("❌ [optimizer.pth] MISSING!")
        is_healthy = False
    else:
        try:
            opt_data = torch.load(opt_path, map_location="cpu", weights_only=False)
            sched_steps = opt_data.get("scheduler_steps")
            num_opt = len(opt_data.get("optimizers", []))
            has_scaler = opt_data.get("scaler") is not None
            print(f"✅ [optimizer.pth] Scheduler Steps: {sched_steps} | Optimizers: {num_opt} | Scaler: {has_scaler}")
            if (
                sched_steps is not None
                and "steps" in info
                and sched_steps not in (info["steps"], info["steps"] - 1)
            ):
                print(f"⚠️ [optimizer.pth] Warning: scheduler_steps ({sched_steps}) unexpected for info.json steps ({info['steps']})")
        except Exception as e:
            print(f"❌ [optimizer.pth] Failed to load: {e}")
            is_healthy = False

    # 4. trainer.pth
    trainer_path = checkpoint_dir / "trainer.pth"
    if not trainer_path.exists():
        print("❌ [trainer.pth] MISSING!")
        is_healthy = False
    else:
        try:
            trainer_data = torch.load(trainer_path, map_location="cpu", weights_only=False)
            global_step = trainer_data.get("global_step")
            world_size = trainer_data.get("world_size")
            num_workers = trainer_data.get("num_workers")

            print(f"✅ [trainer.pth] Top-level Metadata:")
            print(f"   • global_step : {global_step} " + ("(explicit)" if global_step is not None else "⚠️ (legacy missing, will use info.json)"))
            print(f"   • world_size  : {world_size}")
            print(f"   • num_workers : {num_workers}")

            dl_state = trainer_data.get("dataloader", {})
            if dl_state:
                snapshot = dl_state.get("_snapshot", {})
                main_snap = snapshot.get("_main_snapshot", {}) if isinstance(snapshot, dict) else {}
                worker_snaps = snapshot.get("_worker_snapshots", {}) if isinstance(snapshot, dict) else {}

                base_seed = main_snap.get("_base_seed", dl_state.get("_base_seed"))
                yielded = main_snap.get("_sampler_iter_yielded", dl_state.get("_sampler_iter_yielded"))
                print(f"   • DataLoader  : base_seed={base_seed}, sampler_iter_yielded={yielded}")

                # Check worker snapshots (from _snapshot._worker_snapshots or top-level dl_state)
                if not worker_snaps:
                    worker_snaps = {k: dl_state[k] for k in dl_state if k.startswith("worker_")}

                if worker_snaps:
                    print(f"   • Worker Snapshots ({len(worker_snaps)} workers):")
                    for wk in sorted(worker_snaps.keys()):
                        w_snap = worker_snaps[wk]
                        ds_state = w_snap.get("dataset_state", {})
                        if isinstance(ds_state, dict) and "step" in ds_state:
                            print(f"      - {wk}: dataset_state.step = {ds_state['step']} ✅ (elastic step recorded)")
                        elif ds_state == {}:
                            print(f"      - {wk}: dataset_state = {{}} ⚠️ (legacy empty dict; relies on global_step fallback)")
                        else:
                            print(f"      - {wk}: dataset_state = {ds_state}")
                else:
                    # Single worker / num_workers=0
                    ds_state = dl_state.get("dataset_state")
                    if ds_state:
                        print(f"   • Single-worker dataset_state: {ds_state}")
            else:
                print("   ⚠️ [trainer.pth] No dataloader state found!")
        except Exception as e:
            print(f"❌ [trainer.pth] Failed to load: {e}")
            is_healthy = False

    print(f"\n{'-'*70}")
    if is_healthy:
        print("🎉 STATUS: Checkpoint is PROPERLY SAVED and ready for resumption!")
    else:
        print("⚠️ STATUS: Checkpoint has warnings or errors (see above).")
    print(f"{'-'*70}\n")
    return is_healthy


def main():
    parser = argparse.ArgumentParser(
        description="Inspect and validate a training checkpoint directory (epoch-XXXXXXXX)."
    )
    parser.add_argument(
        "checkpoint_dir",
        type=Path,
        help="Path to checkpoint directory (e.g. /path/to/epoch-00000200 or run directory).",
    )
    args = parser.parse_args()

    target = args.checkpoint_dir
    if not target.exists():
        print(f"Error: Path does not exist: {target}", file=sys.stderr)
        sys.exit(1)

    # If user passed a parent run directory containing epoch-* folders, inspect the latest
    if target.is_dir() and not (target / "info.json").exists():
        epoch_dirs = sorted(
            [d for d in target.glob("epoch-*") if d.is_dir()],
            key=lambda d: d.name,
        )
        if epoch_dirs:
            print(f"Found {len(epoch_dirs)} checkpoint(s) in {target}. Inspecting latest: {epoch_dirs[-1].name}")
            target = epoch_dirs[-1]

    healthy = inspect_checkpoint(target)
    sys.exit(0 if healthy else 1)


if __name__ == "__main__":
    main()
