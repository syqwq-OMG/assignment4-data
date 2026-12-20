"""ECNU CS336 Assignment 4 training entrypoint (matches doc/assign4-ecnu.md exact hyperparameters).

Supports:
  - Full 100,000-step official course training run (default parameters from doc/assign4-ecnu.md)
  - Fast proxy ablations via CLI overrides (--train-steps, --eval-interval, --eval-iterations)
  - Single-GPU or multi-GPU DDP via torchrun
  - SwanLab / W&B / local JSONL logging + exact last-8 eval_loss average calculation
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Prevent OpenMP/MKL oversubscription on cgroup-throttled containers before importing torch
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch.distributed import barrier, destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import trange

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cs336_basics.data import get_batch
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import get_cosine_lr

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@dataclass
class ECNUModelConfig:
    vocab_size: int = 50257
    context_length: int = 512
    d_model: int = 768
    d_ff: int = 2048
    num_layers: int = 12
    num_heads: int = 12
    rope_theta: float | None = 10000.0


@dataclass
class ECNUTrainingConfig:
    seed: int = 0
    dtype: str = "bfloat16"
    train_batch_size: int = 128
    eval_batch_size: int = 128
    train_steps: int = 100_000
    gradient_accumulation_steps: int = 1
    compile: bool = True
    eval_iterations: int = 1_000
    eval_interval: int = 2_000
    max_grad_norm: float | None = 1.0
    device: str = "cuda"
    lr: float = 1e-3
    warmup_ratio: float = 0.01
    weight_decay: float = 0.1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    adam_eps: float = 1e-9
    logger_backend: str = "none"  # "none", "swanlab", or "wandb"
    experiment_name: str = "ecnu_run"
    wandb_project: str | None = "assignment4-data"
    wandb_entity: str | None = None
    swanlab_project: str = "assignment4-data"
    swanlab_workspace: str | None = None
    swanlab_mode: str = "offline"
    swanlab_logdir: str = "./swanlog"
    log_interval: int = 20
    save_checkpoints: bool = False


@dataclass
class ECNUPathsConfig:
    train_bin: Path
    valid_bin: Path
    model_output: Path


@dataclass
class ECNUConfig:
    paths: ECNUPathsConfig
    model: ECNUModelConfig = field(default_factory=ECNUModelConfig)
    training: ECNUTrainingConfig = field(default_factory=ECNUTrainingConfig)


@torch.no_grad()
def estimate_dev_loss(
    model: torch.nn.Module,
    dev_dataset: npt.NDArray,
    batch_size: int,
    eval_iters: int,
    device: str,
    context_length: int,
    amp_ctx,
) -> float:
    model.eval()
    losses = torch.zeros(eval_iters, device=device)
    for k in range(eval_iters):
        batch_x, batch_y = get_batch(
            dev_dataset,
            batch_size=batch_size,
            context_length=context_length,
            device=device,
        )
        with amp_ctx:
            logits = model(batch_x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), batch_y.view(-1))
        losses[k] = loss.item()
    model.train()
    return float(losses.mean().item())


def train_ecnu(cfg: ECNUConfig) -> dict:
    # Avoid OpenMP thread oversubscription on cgroup-throttled containers (e.g. 2 vCPUs on 192-core host)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    train_data = np.memmap(cfg.paths.train_bin, dtype=np.uint16, mode="r")
    dev_data = np.memmap(cfg.paths.valid_bin, dtype=np.uint16, mode="r")

    is_ddp = int(os.environ.get("RANK", -1)) != -1
    if is_ddp:
        init_process_group(backend="nccl")
        ddp_rank = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ["LOCAL_RANK"])
        ddp_world_size = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{ddp_local_rank}"
        torch.cuda.set_device(device)
        seed = cfg.training.seed + ddp_rank
        is_master = ddp_rank == 0
    else:
        device = cfg.training.device
        if device.startswith("cuda:"):
            torch.cuda.set_device(device)
        ddp_world_size = 1
        seed = cfg.training.seed
        is_master = True

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = BasicsTransformerLM(
        vocab_size=cfg.model.vocab_size,
        context_length=cfg.model.context_length,
        d_model=cfg.model.d_model,
        num_layers=cfg.model.num_layers,
        num_heads=cfg.model.num_heads,
        d_ff=cfg.model.d_ff,
        rope_theta=cfg.model.rope_theta,
    )

    tokens_per_step = (
        cfg.training.gradient_accumulation_steps
        * ddp_world_size
        * cfg.training.train_batch_size
        * cfg.model.context_length
    )

    exp_logger = None
    metrics_path = cfg.paths.model_output / "metrics.jsonl"
    if is_master:
        cfg.paths.model_output.mkdir(parents=True, exist_ok=True)
        (cfg.paths.model_output / "model_config.json").write_text(
            json.dumps(model.config, indent=4), encoding="utf-8"
        )
        cfg_dump = {
            "paths": {k: str(v) for k, v in asdict(cfg.paths).items()},
            "model": asdict(cfg.model),
            "training": asdict(cfg.training),
            "train_bin_tokens": int(len(train_data)),
            "valid_bin_tokens": int(len(dev_data)),
            "tokens_per_step": tokens_per_step,
        }
        (cfg.paths.model_output / "run_config.json").write_text(
            json.dumps(cfg_dump, indent=2), encoding="utf-8"
        )
        logger.info(
            f"Train tokens={len(train_data):,}, Valid tokens={len(dev_data):,}, "
            f"Tokens/step={tokens_per_step:,}, Total steps={cfg.training.train_steps:,}"
        )

        if cfg.training.logger_backend == "wandb":
            import wandb

            wandb.init(
                entity=cfg.training.wandb_entity,
                project=cfg.training.wandb_project,
                name=cfg.training.experiment_name,
                config=cfg_dump,
            )
            exp_logger = ("wandb", wandb)
        elif cfg.training.logger_backend == "swanlab":
            import swanlab

            swanlab.init(
                project=cfg.training.swanlab_project,
                workspace=cfg.training.swanlab_workspace,
                experiment_name=cfg.training.experiment_name,
                config=cfg_dump,
                mode=cfg.training.swanlab_mode,
                logdir=cfg.training.swanlab_logdir,
            )
            exp_logger = ("swanlab", swanlab)

    torch_dtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[cfg.training.dtype]
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch_dtype)

    model = model.to(device)
    if cfg.training.compile:
        model = torch.compile(model)
    if is_ddp:
        model = DDP(model, device_ids=[int(os.environ["LOCAL_RANK"])])
    raw_model = model.module if is_ddp else model

    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
    optim_groups = [
        {"params": [p for p in param_dict.values() if p.dim() >= 2], "weight_decay": cfg.training.weight_decay},
        {"params": [p for p in param_dict.values() if p.dim() < 2], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(
        optim_groups,
        lr=cfg.training.lr,
        betas=(cfg.training.adam_beta1, cfg.training.adam_beta2),
        eps=cfg.training.adam_eps,
        fused=True,
    )

    def _log_metric(payload: dict, step: int) -> None:
        if not is_master:
            return
        record = {"step": step, **payload}
        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(record) + "\n")
        if exp_logger is not None:
            exp_logger[1].log(payload, step=step)

    batch_x, batch_y = get_batch(
        train_data,
        batch_size=cfg.training.train_batch_size,
        context_length=cfg.model.context_length,
        device=device,
    )

    eval_history: list[tuple[int, float]] = []
    t_start = time.perf_counter()

    for i in trange(cfg.training.train_steps, desc="Training", disable=not is_master):
        lr = get_cosine_lr(
            i,
            max_learning_rate=cfg.training.lr,
            min_learning_rate=cfg.training.lr * 0.1,
            warmup_iters=int(cfg.training.train_steps * cfg.training.warmup_ratio),
            cosine_cycle_iters=cfg.training.train_steps,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        for micro_idx in range(cfg.training.gradient_accumulation_steps):
            if is_ddp:
                model.require_backward_grad_sync = (
                    micro_idx == cfg.training.gradient_accumulation_steps - 1
                )
            with amp_ctx:
                logits = model(batch_x)
                next_batch_x, next_batch_y = get_batch(
                    train_data,
                    batch_size=cfg.training.train_batch_size,
                    context_length=cfg.model.context_length,
                    device=device,
                )
                loss = (
                    F.cross_entropy(logits.view(-1, logits.size(-1)), batch_y.view(-1))
                    / cfg.training.gradient_accumulation_steps
                )
            loss.backward()
            batch_x, batch_y = next_batch_x, next_batch_y

        if cfg.training.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.max_grad_norm)

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        loss_float = loss.item() * cfg.training.gradient_accumulation_steps
        if is_master and i % cfg.training.log_interval == 0:
            _log_metric({"train_loss": round(loss_float, 6), "lr": lr}, step=i)

        if i != 0 and i % cfg.training.eval_interval == 0:
            if is_ddp:
                barrier()
            if is_master:
                dev_loss = estimate_dev_loss(
                    model=raw_model,
                    dev_dataset=dev_data,
                    batch_size=cfg.training.eval_batch_size,
                    eval_iters=cfg.training.eval_iterations,
                    device=device,
                    context_length=cfg.model.context_length,
                    amp_ctx=amp_ctx,
                )
                eval_history.append((i, dev_loss))
                elapsed = time.perf_counter() - t_start
                logger.info(
                    f"Step {i:>6d}/{cfg.training.train_steps} | train_loss={loss_float:.4f} | "
                    f"eval_loss={dev_loss:.4f} | lr={lr:.2e} | elapsed={elapsed:.1f}s"
                )
                _log_metric({"eval_loss": round(dev_loss, 6)}, step=i)

                if cfg.training.save_checkpoints:
                    ckpt_dir = cfg.paths.model_output / f"step_{i:010d}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(raw_model.state_dict(), ckpt_dir / "model.pt")
            if is_ddp:
                barrier()

    summary: dict = {}
    if is_ddp:
        barrier()
    if is_master:
        final_dev_loss = estimate_dev_loss(
            model=raw_model,
            dev_dataset=dev_data,
            batch_size=cfg.training.eval_batch_size,
            eval_iters=cfg.training.eval_iterations,
            device=device,
            context_length=cfg.model.context_length,
            amp_ctx=amp_ctx,
        )
        eval_history.append((cfg.training.train_steps, final_dev_loss))
        _log_metric({"eval_loss": round(final_dev_loss, 6)}, step=cfg.training.train_steps)

        last_8 = [v for _, v in eval_history[-8:]]
        mean_last_8 = float(np.mean(last_8))
        total_elapsed = time.perf_counter() - t_start

        summary = {
            "train_bin": str(cfg.paths.train_bin),
            "valid_bin": str(cfg.paths.valid_bin),
            "train_steps": cfg.training.train_steps,
            "final_eval_loss": round(final_dev_loss, 5),
            "last_8_eval_losses": [round(v, 5) for v in last_8],
            "mean_last_8_eval_loss": round(mean_last_8, 5),
            "eval_history": [(s, round(v, 5)) for s, v in eval_history],
            "elapsed_seconds": round(total_elapsed, 2),
        }
        (cfg.paths.model_output / "eval_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        logger.info(
            f"Finished in {total_elapsed:.1f}s | final_eval_loss={final_dev_loss:.5f} | "
            f"mean_last_8_eval_loss={mean_last_8:.5f}"
        )

        if cfg.training.save_checkpoints:
            torch.save(raw_model.state_dict(), cfg.paths.model_output / "model.pt")

        if exp_logger is not None and exp_logger[0] == "wandb":
            exp_logger[1].finish()
        elif exp_logger is not None and exp_logger[0] == "swanlab":
            exp_logger[1].finish()

    if is_ddp:
        barrier()
        destroy_process_group()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="ECNU CS336 Assignment 4 LM training script.")
    parser.add_argument("--train-bin", type=Path, required=True)
    parser.add_argument("--valid-bin", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, required=True)
    parser.add_argument("--train-steps", type=int, default=100_000)
    parser.add_argument("--train-batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--eval-interval", type=int, default=2_000)
    parser.add_argument("--eval-iterations", type=int, default=1_000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--logger", choices=["none", "swanlab", "wandb"], default="none")
    parser.add_argument("--experiment-name", type=str, default="ecnu_run")
    parser.add_argument("--swanlab-mode", type=str, default="offline")
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = ECNUConfig(
        paths=ECNUPathsConfig(
            train_bin=args.train_bin,
            valid_bin=args.valid_bin,
            model_output=args.model_output,
        ),
        training=ECNUTrainingConfig(
            seed=args.seed,
            train_batch_size=args.train_batch_size,
            eval_batch_size=args.eval_batch_size if args.eval_batch_size is not None else args.train_batch_size,
            train_steps=args.train_steps,
            gradient_accumulation_steps=args.grad_accum_steps,
            compile=not args.no_compile,
            eval_interval=args.eval_interval,
            eval_iterations=args.eval_iterations,
            device=args.device,
            lr=args.lr,
            logger_backend=args.logger,
            experiment_name=args.experiment_name,
            swanlab_mode=args.swanlab_mode,
            save_checkpoints=args.save_checkpoints,
        ),
    )
    summary = train_ecnu(cfg)
    if summary:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
