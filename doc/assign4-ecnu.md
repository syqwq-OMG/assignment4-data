+ 任务详情：[Assignment 4: Data (Spring 2026 PDF)](https://github.com/stanford-cs336/assignment4-data/blob/main/cs336_assignment4_data.pdf)
+ 代码仓库：[CS336 Assignment 4: Data](https://github.com/stanford-cs336/assignment4-data)
+ 预训练代码：[scripts/train.py](https://github.com/stanford-cs336/assignment4-data/blob/main/scripts/train.py)
+ 训练配置：[cs336_basics/train_config.py](https://github.com/stanford-cs336/assignment4-data/blob/main/cs336_basics/train_config.py)
+ Assignment 分数：15 分
+ 作业形式：小组作业

| 实验阶段 | 数据预处理 | 模型预训练 |
| --- | --- | --- |
| 服务器 | 校内服务器（172 开头） | 训练服务器（120 开头） |
| 主要任务 | 数据清洗、过滤、去重、Tokenization | 语言模型预训练与评估 |
| 计算资源 | 所有用户共享 CPU 资源 | 每组 2 张 RTX 5090 |
| 时间限制 | — | 6 小时 |
| 输出结果 | 各小组自己处理后的训练数据 | 模型权重及实验日志 |


# 任务描述
基于 Common Crawl WET 格式数据进行预训练数据加工，包括文本清洗、语言识别、质量过滤、有害内容过滤、数据去重等，而后经过统一预训练，在 Paloma `c4_100_domains` subset 上进行效果验证。数据处理方法参考 Stanford CS336 Spring 2026 Assignment 4，具体实验要求以本课程说明为准。

+ 本次任务的核心在于数据处理，因此模型和预训练流程统一使用指定的版本。各小组自行下载 Stanford CS336 Spring 2026 Assignment 4 的完整代码仓库至自己的工作目录。

```bash
# 进入本组工作目录
cd /data/lmfs2026/$(whoami)

# 下载代码仓库
git clone https://github.com/stanford-cs336/assignment4-data.git
cd assignment4-data

# 创建虚拟环境并安装依赖
uv sync

# 安装 SwanLab
uv add swanlab
```

    - 预训练入口：`scripts/train.py`
    - 模型与训练配置：`cs336_basics/train_config.py`

#### 计算资源
+ 每组分配 2 张 NVIDIA GeForce RTX 5090 GPU。
+ 显存：32GB GDDR7 × 2。
+ 训练方式：Distributed Data Parallel（DDP）。
+ 混合精度训练：BF16
+ 每组正式模型训练时间上限为 6 小时，以 W&B 或 SwanLab 中单次完整实验的运行时间为准。
+ 模型必须从随机初始化开始训练，禁止加载已有模型权重或通过 Checkpoint 进行断点续训。
+ 禁止将多次训练记录拼接后提交。
+ 数据预处理阶段不计入模型训练时间。

#### 模型配置
+ Architecture：d_model=768, d_ff=2048, num_layers=12, num_heads=12
+ Tokenizer：GPT-2，vocab size 为 50257。
+ Context Length：512。
+ RoPE Theta：10000。

#### 训练配置
+ train_batch_size=16（Per GPU）  
gradient_accumulation_steps=4  
global_batch_size=128  
train_steps=50000  
dtype=bfloat16  
Learning Rate：1e-3，1% warmup ratio  
Optimizer：AdamW  
Weight Decay：0.1  
eval_batch_size=16  
eval_interval=2000, eval_iterations=200  
seed=0

有效 Batch Size 计算：

$ \text{Global Batch Size}
= \text{Batch Size per GPU} \times \text{GPU 数量} \times \text{Gradient Accumulation Steps}
= 16 \times 2 \times 4
= 128 $

总训练 Token 数量约为：

$ \text{Total Tokens}
= \text{Global Batch Size} \times \text{Context Length} \times \text{Train Steps}
= 128 \times 512 \times 50000
= 3,276,800,000
\approx 3.28\text{B} $

_<font style="color:#DF2A3F;">若出现显存OOM，由课程统一调整单卡 Batch Size 及梯度累积步数，保持 Global Batch Size 和总训练 Token 数量不变。</font>_

#### <font style="color:#000000;">数据预处理（本阶段统一在校内服务器</font>_<u><font style="color:#000000;">172 开头</font></u>_<font style="color:#000000;">上完成）</font>
本次实验提供 1996 个 Common Crawl WET 文件，各小组需要自行完成数据清洗、过滤、去重及 Tokenization 等处理，最终存储格式参考 Valid 数据。

+ 原始 CC 数据可能包含色情、暴力、个人隐私等有害或敏感内容，请在查看及处理数据时注意。
+ 训练数据获取路径：
    - 数据盘：/ai/lmfs2026/commoncrawl/cc202647-2000/
    - 系统盘：/home/commoncrawl/cc202647-2000/

#### 数据传输
数据预处理完成后，各小组需将生成的用于训练的数据文件从校内服务器传输至训练服务器。

训练服务器目标目录：

```plain
/data/lmfs2026/{your_group_name}/data/
```

**<font style="color:#DF2A3F;">各小组需保留最终用于正式训练的数据文件，作为本次作业的提交内容之一。</font>**

#### <font style="color:#000000;">Valid 数据</font>
已经存放在下面路径：

```plain
/data/lmfs2026/paloma/paloma_c4_100_domain.bin
```

    - **使用 GPT-2 Tokenizer 对每篇文档进行编码。**
    - **不同文档拼接为一个连续的长序列，使用 **`**<|endoftext|>**`**（Token ID 为 50256）分隔。**
    - **预训练数据采用相同的编码及分隔方式，以 **`**np.uint16**`** 类型存储为 **`**.bin**`** 二进制文件。**
+  建议通读**官方 Assignment** 文档，重点关注语言识别、敏感信息处理、有害内容过滤、数据质量过滤、精确去重及 MinHash 近似去重等相关内容。

#### <font style="color:#000000;">模型训练</font>
由于本次实验提供的服务器与 Stanford 官方实验环境存在差异，请统一使用本课件下方提供的配置替换官方默认配置，各小组不得自行修改模型结构及训练超参数。

```python
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PathsConfig:
    train_bin: Path
    valid_bin: Path
    model_output: Path


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    context_length: int = 512

    d_model: int = 768
    d_ff: int = 2048
    num_layers: int = 12
    num_heads: int = 12

    rope_theta: float = 10000.0


@dataclass
class TrainingConfig:
    seed: int = 0
    dtype: str = "bfloat16"

    # 2 x RTX 5090 (32GB per GPU)
    # Global batch size = 16 * 2 * 4 = 128
    train_batch_size: int = 16
    eval_batch_size: int = 16
    train_steps: int = 50_000
    gradient_accumulation_steps: int = 4

    # Training
    compile: bool = True
    device: str = "cuda"
    max_grad_norm: float | None = 1.0

    # Evaluation
    eval_iterations: int = 200
    eval_interval: int = 2_000

    # Learning rate
    lr: float = 1e-3
    warmup_ratio: float = 0.01

    # AdamW
    weight_decay: float = 0.1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    adam_eps: float = 1e-9

    # Experiment tracking
    logger_backend: str = "swanlab"
    experiment_name: str = "group_01"

    # Weights & Biases
    wandb_project: str | None = "assignment4-data"
    wandb_entity: str | None = None

    # SwanLab
    swanlab_project: str = "assignment4-data"
    swanlab_workspace: str | None = None
    swanlab_mode: str = "online"
    swanlab_logdir: str = "../swanlog"

    # Logging
    log_interval: int = 20

    # Checkpoints
    save_checkpoints: bool = True


@dataclass
class Config:
    paths: PathsConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(
        default_factory=TrainingConfig
    )
```

随后将原有 `scripts/train.py` 文件中的内容全部删除，替换为以下完整代码。

```python
from __future__ import annotations

import argparse
import json
import os
import time

from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

# ============================================================
# NCCL settings for RTX 5090
# ============================================================

os.environ["NCCL_SHM_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["NCCL_ALGO"] = "Ring"

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import trange

from cs336_basics.data import get_batch
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import get_cosine_lr
from cs336_basics.train_config import Config, PathsConfig


# ============================================================
# 1. Experiment tracking
# ============================================================

def init_tracker(cfg, world_size):

    config_dict = asdict(cfg)

    config_dict["paths"] = {
        k: str(v)
        for k, v in config_dict["paths"].items()
    }

    config_dict["world_size"] = world_size

    config_dict["global_batch_size"] = (
        cfg.training.train_batch_size
        * world_size
        * cfg.training.gradient_accumulation_steps
    )

    config_dict["total_training_tokens"] = (
        config_dict["global_batch_size"]
        * cfg.model.context_length
        * cfg.training.train_steps
    )

    config_dict["gpu_name"] = torch.cuda.get_device_name(0)

    config_dict["cuda_visible_devices"] = os.environ.get(
        "CUDA_VISIBLE_DEVICES"
    )

    if cfg.training.logger_backend == "wandb":

        import wandb as tracker

        tracker.init(
            project=cfg.training.wandb_project,
            entity=cfg.training.wandb_entity,
            name=cfg.training.experiment_name,
            config=config_dict,
        )

    elif cfg.training.logger_backend == "swanlab":

        import swanlab as tracker

        Path(cfg.training.swanlab_logdir).mkdir(
            parents=True,
            exist_ok=True,
        )

        tracker.init(
            project=cfg.training.swanlab_project,
            workspace=cfg.training.swanlab_workspace,
            experiment_name=cfg.training.experiment_name,
            mode=cfg.training.swanlab_mode,
            logdir=cfg.training.swanlab_logdir,
            config=config_dict,
        )

    else:
        raise ValueError(
            f"Unknown logger: {cfg.training.logger_backend}"
        )

    return tracker


# ============================================================
# 2. Validation
# ============================================================

@torch.no_grad()
def estimate_dev_loss(
    model,
    dev_dataset,
    cfg,
    device,
):

    model.eval()

    losses = torch.zeros(
        cfg.training.eval_iterations,
        device=device,
    )

    # Use identical validation samples across groups.
    with torch.random.fork_rng(devices=[]):

        torch.random.default_generator.manual_seed(
            cfg.training.seed + 10000
        )

        for i in range(cfg.training.eval_iterations):

            x, y = get_batch(
                dev_dataset,
                batch_size=cfg.training.eval_batch_size,
                context_length=cfg.model.context_length,
                device=device,
            )

            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
            )

            losses[i] = loss.detach()

    model.train()

    return losses.mean().item()


# ============================================================
# 3. Save latest checkpoint
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    cfg,
    step,
    dev_loss,
):

    checkpoint_path = cfg.paths.model_output / "latest.pt"
    temp_path = cfg.paths.model_output / "latest.tmp"

    config_dict = asdict(cfg)

    config_dict["paths"] = {
        k: str(v)
        for k, v in config_dict["paths"].items()
    }

    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config_dict,
            "eval_loss": dev_loss,
        },
        temp_path,
    )

    os.replace(temp_path, checkpoint_path)

    print(f"Checkpoint saved: {checkpoint_path}")


# ============================================================
# 4. Training
# ============================================================

def train_from_config(cfg: Config):

    # --------------------------------------------------------
    # Check GPU allocation
    # --------------------------------------------------------

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError(
            "Please set CUDA_VISIBLE_DEVICES "
            "to your assigned GPU IDs."
        )

    if torch.cuda.device_count() != 2:
        raise RuntimeError(
            "Exactly 2 GPUs must be visible. "
            "Please check CUDA_VISIBLE_DEVICES."
        )

    # --------------------------------------------------------
    # Initialize DDP
    # --------------------------------------------------------

    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(minutes=60),
    )

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    device = f"cuda:{local_rank}"
    is_master_process = rank == 0

    if world_size != 2:
        raise ValueError(
            "This assignment requires 2 GPUs."
        )

    torch.set_float32_matmul_precision("high")

    torch.manual_seed(cfg.training.seed)

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    train_data = np.memmap(
        cfg.paths.train_bin,
        dtype=np.uint16,
        mode="r",
    )

    dev_data = np.memmap(
        cfg.paths.valid_bin,
        dtype=np.uint16,
        mode="r",
    )

    if len(train_data) <= cfg.model.context_length:
        raise ValueError("Training dataset is too small.")

    if len(dev_data) <= cfg.model.context_length:
        raise ValueError("Validation dataset is too small.")

    # --------------------------------------------------------
    # Initialize model
    # --------------------------------------------------------

    model = BasicsTransformerLM(
        vocab_size=cfg.model.vocab_size,
        context_length=cfg.model.context_length,
        d_model=cfg.model.d_model,
        num_layers=cfg.model.num_layers,
        num_heads=cfg.model.num_heads,
        d_ff=cfg.model.d_ff,
        rope_theta=cfg.model.rope_theta,
    )

    model = model.to(device)

    raw_model = model

    if cfg.training.compile:
        model = torch.compile(model)

    model = DDP(
        model,
        device_ids=[local_rank],
    )

    # Different sampling seeds for each GPU.
    torch.manual_seed(cfg.training.seed + rank)

    # --------------------------------------------------------
    # Training information
    # --------------------------------------------------------

    accumulation_steps = (
        cfg.training.gradient_accumulation_steps
    )

    global_batch_size = (
        cfg.training.train_batch_size
        * world_size
        * accumulation_steps
    )

    tokens_per_step = (
        global_batch_size
        * cfg.model.context_length
    )

    total_training_tokens = (
        tokens_per_step
        * cfg.training.train_steps
    )

    tracker = None

    if is_master_process:

        cfg.paths.model_output.mkdir(
            parents=True,
            exist_ok=True,
        )

        tracker = init_tracker(cfg, world_size)

        total_params = sum(
            p.numel() for p in raw_model.parameters()
        )

        print("=" * 60)
        print("Assignment 4: Data")
        print("=" * 60)

        print(
            "CUDA_VISIBLE_DEVICES:",
            os.environ["CUDA_VISIBLE_DEVICES"],
        )

        print(f"GPU count: {world_size}")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        print(f"Model parameters: {total_params:,}")
        print(f"Global batch size: {global_batch_size}")
        print(f"Tokens per step: {tokens_per_step:,}")
        print(f"Training steps: {cfg.training.train_steps:,}")
        print(f"Total training tokens: {total_training_tokens:,}")
        print(f"Dataset tokens: {len(train_data):,}")
        print(f"Validation tokens: {len(dev_data):,}")
        print(f"Logger: {cfg.training.logger_backend}")

        print("=" * 60)

        with open(
            cfg.paths.model_output / "model_config.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(asdict(cfg.model), f, indent=4)

        with open(
            cfg.paths.model_output / "training_config.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(asdict(cfg.training), f, indent=4)

    # --------------------------------------------------------
    # Initialize AdamW optimizer
    # --------------------------------------------------------

    decay_params = [
        p for p in model.parameters()
        if p.requires_grad and p.dim() >= 2
    ]

    no_decay_params = [
        p for p in model.parameters()
        if p.requires_grad and p.dim() < 2
    ]

    optimizer = torch.optim.AdamW(
        [
            {
                "params": decay_params,
                "weight_decay": cfg.training.weight_decay,
            },
            {
                "params": no_decay_params,
                "weight_decay": 0.0,
            },
        ],
        lr=cfg.training.lr,
        betas=(
            cfg.training.adam_beta1,
            cfg.training.adam_beta2,
        ),
        eps=cfg.training.adam_eps,
        fused=True,
    )

    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[cfg.training.dtype]

    optimizer.zero_grad(set_to_none=True)

    model.train()

    progress_bar = trange(
        cfg.training.train_steps,
        desc="Training",
        disable=not is_master_process,
    )

    # --------------------------------------------------------
    # Initialize timing
    # --------------------------------------------------------

    dist.barrier()
    torch.cuda.synchronize()

    training_start_time = time.perf_counter()
    last_log_time = training_start_time

    validation_losses = []

    # ========================================================
    # Training loop
    # ========================================================

    for i in progress_bar:

        step = i + 1

        # Learning rate schedule
        lr = get_cosine_lr(
            i,
            max_learning_rate=cfg.training.lr,
            min_learning_rate=cfg.training.lr * 0.1,
            warmup_iters=int(
                cfg.training.train_steps
                * cfg.training.warmup_ratio
            ),
            cosine_cycle_iters=cfg.training.train_steps,
        )

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        step_loss = torch.zeros(
            (),
            device=device,
        )

        # ----------------------------------------------------
        # Gradient accumulation
        # ----------------------------------------------------

        for micro_step in range(accumulation_steps):

            x, y = get_batch(
                train_data,
                batch_size=cfg.training.train_batch_size,
                context_length=cfg.model.context_length,
                device=device,
            )

            sync_context = (
                model.no_sync()
                if micro_step < accumulation_steps - 1
                else nullcontext()
            )

            with sync_context:

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch_dtype,
                    enabled=torch_dtype != torch.float32,
                ):

                    logits = model(x)

                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        y.reshape(-1),
                    )

                    loss = loss / accumulation_steps

                loss.backward()

                step_loss += loss.detach()

        # ----------------------------------------------------
        # Gradient clipping
        # ----------------------------------------------------

        if cfg.training.max_grad_norm is not None:

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg.training.max_grad_norm,
            )

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        metrics = {}

        # ----------------------------------------------------
        # Training logs
        # ----------------------------------------------------

        if step % cfg.training.log_interval == 0:

            dist.all_reduce(
                step_loss,
                op=dist.ReduceOp.SUM,
            )

            step_loss /= world_size

            if is_master_process:

                torch.cuda.synchronize()

                current_time = time.perf_counter()

                elapsed_time = (
                    current_time - training_start_time
                )

                interval_time = (
                    current_time - last_log_time
                )

                tokens_per_second = (
                    tokens_per_step
                    * cfg.training.log_interval
                    / interval_time
                )

                peak_memory_gb = (
                    torch.cuda.max_memory_allocated(device)
                    / 1024**3
                )

                train_loss = step_loss.item()

                progress_bar.set_postfix(
                    loss=f"{train_loss:.4f}",
                    lr=f"{lr:.2e}",
                    tokens_s=f"{tokens_per_second:.0f}",
                    hours=f"{elapsed_time / 3600:.2f}",
                    memory=f"{peak_memory_gb:.2f}GB",
                )

                metrics["train_loss"] = train_loss
                metrics["lr"] = lr

                metrics["tokens_per_second"] = (
                    tokens_per_second
                )

                metrics["elapsed_hours"] = (
                    elapsed_time / 3600
                )

                metrics["peak_memory_gb"] = (
                    peak_memory_gb
                )

                metrics["trained_tokens"] = (
                    step * tokens_per_step
                )

                last_log_time = current_time

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        if (
            step % cfg.training.eval_interval == 0
            or step == cfg.training.train_steps
        ):

            dist.barrier()

            if is_master_process:

                validation_start_time = time.perf_counter()

                dev_loss = estimate_dev_loss(
                    model=raw_model,
                    dev_dataset=dev_data,
                    cfg=cfg,
                    device=device,
                )

                validation_time = (
                    time.perf_counter()
                    - validation_start_time
                )

                validation_losses.append(dev_loss)

                metrics["eval_loss"] = dev_loss
                metrics["eval_time_seconds"] = validation_time

                print(
                    f"\nStep {step}, "
                    f"Validation Loss: {dev_loss:.6f}, "
                    f"Validation Time: {validation_time:.2f}s"
                )

                # Calculate mean of the latest 8 validations.
                if len(validation_losses) >= 8:

                    mean_last_8 = (
                        sum(validation_losses[-8:]) / 8
                    )

                    metrics["last_8_eval_loss"] = mean_last_8

                    print(
                        f"Last 8 mean validation loss: "
                        f"{mean_last_8:.6f}"
                    )

                # Save validation results locally.
                with open(
                    cfg.paths.model_output
                    / "validation_results.json",
                    "w",
                    encoding="utf-8",
                ) as f:

                    json.dump(
                        {
                            "step": step,
                            "validation_losses": validation_losses,
                            "last_8_mean": (
                                sum(validation_losses[-8:]) / 8
                                if len(validation_losses) >= 8
                                else None
                            ),
                        },
                        f,
                        indent=4,
                    )

                # Save the latest checkpoint.
                if cfg.training.save_checkpoints:

                    save_checkpoint(
                        model=raw_model,
                        optimizer=optimizer,
                        cfg=cfg,
                        step=step,
                        dev_loss=dev_loss,
                    )

            dist.barrier()

        # ----------------------------------------------------
        # Record metrics
        # ----------------------------------------------------

        if is_master_process and metrics:

            tracker.log(
                metrics,
                step=step,
            )

    # ========================================================
    # Save final model
    # ========================================================

    if is_master_process:

        torch.save(
            raw_model.state_dict(),
            cfg.paths.model_output / "model.pt",
        )

        total_time = (
            time.perf_counter() - training_start_time
        )

        print("=" * 60)
        print("Training completed.")
        print(f"Total training time: {total_time / 3600:.2f} h")

        print(
            f"Average throughput: "
            f"{total_training_tokens / total_time:.2f} tokens/s"
        )

        if len(validation_losses) >= 8:

            final_score = sum(validation_losses[-8:]) / 8

            print(f"Final evaluation score: {final_score:.6f}")

        print(f"Model saved to: {cfg.paths.model_output}")
        print("=" * 60)

        tracker.finish()

    dist.barrier()


# ============================================================
# 5. Local training entrypoint
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-bin",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--valid-bin",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("./outputs"),
    )

    parser.add_argument(
        "--experiment-name",
        type=str,
        default="group_01",
    )

    parser.add_argument(
        "--logger-backend",
        type=str,
        choices=["wandb", "swanlab"],
        default="swanlab",
    )

    args = parser.parse_args()

    cfg = Config(
        paths=PathsConfig(
            train_bin=args.train_bin,
            valid_bin=args.valid_bin,
            model_output=args.model_output,
        )
    )

    cfg.training.experiment_name = args.experiment_name
    cfg.training.logger_backend = args.logger_backend

    try:

        train_from_config(cfg)

    finally:

        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

完成训练数据处理及上述两个文件的替换后，在 `assignment4-data` 仓库根目录下执行以下命令。

##### 使用 SwanLab 记录实验
```bash
export GROUP_DIR=/data/lmfs2026/$(whoami)

cd "$GROUP_DIR/assignment4-data"

# 按照本组实际分配情况修改
export CUDA_VISIBLE_DEVICES=x,y

# 首次使用时登录 SwanLab
uv run swanlab login

# 启动双卡训练
uv run torchrun \
    --standalone \
    --nproc_per_node=2 \
    scripts/train.py \
    --train-bin "$GROUP_DIR/data/训练数据" \
    --valid-bin /data/lmfs2026/paloma/paloma_c4_100_domain.bin \
    --model-output "$GROUP_DIR/outputs" \
    --experiment-name "$(whoami)" \
    --logger-backend swanlab
```

##### 使用 W&B 记录实验
```bash
export GROUP_DIR=/data/lmfs2026/$(whoami)

cd "$GROUP_DIR/assignment4-data"

# 按照本组实际分配情况修改
export CUDA_VISIBLE_DEVICES=x,y

# 登录 W&B
uv run wandb login

uv run torchrun \
    --standalone \
    --nproc_per_node=2 \
    scripts/train.py \
    --train-bin "$GROUP_DIR/data/训练数据" \
    --valid-bin /data/lmfs2026/paloma/paloma_c4_100_domain.bin \
    --model-output "$GROUP_DIR/outputs" \
    --experiment-name "$(whoami)" \
    --logger-backend wandb
```

<font style="color:#000000;"> </font>

#### <font style="color:#000000;">评估方式</font>
<font style="color:#000000;">提交 wandb/swanlab 记录，按最后 8 个 valid loss 的评估作为打分依据</font>

# 提交
提交完整的 W&B 或 SwanLab 实验记录（带 logs 明细），包含 Training Loss、Validation Loss、Learning Rate 及完整训练配置。以最后 8 次 Validation Loss（`eval_loss`）的算术平均值作为最终评分依据，数值越低越好。

保留好小组的训练数据在/data/lmfs2026/{your_group_name}/data/文件夹下。
