Credit & Source：[Stanford CS336 Spring 2026 – Assignment 4: Data](https://github.com/stanford-cs336/assignment4-data/tree/main)

+ 任务详情：[Assignment 4: Data (Spring 2026 PDF)](https://github.com/stanford-cs336/assignment4-data/blob/main/cs336_assignment4_data.pdf)
+ Assignment 分数：15 分
+ 作业形式：小组作业

# 任务描述
基于 Common Crawl WET 格式数据进行预训练数据加工，包括文本清洗、语言识别、质量过滤、有害内容过滤、数据去重等，而后经过统一预训练，在 Paloma `c4_100_domains` subset 上进行效果验证。数据处理方法参考 Stanford CS336 Spring 2026 Assignment 4，具体实验要求以本课程说明为准。

+ 本次任务的核心在于数据处理，因此模型和预训练流程统一使用课程组提供的版本。预训练入口为 `cs336-basics/scripts/train.py`，注意将 `--config-name=experiment/your_data` 修改为自己的实验配置。
    - <font style="color:#000000;">预训练入口：</font>`<font style="color:#000000;">scripts/train.py</font>`
    - <font style="color:#000000;">模型与训练配置：</font>`<font style="color:#000000;">cs336_basics/train_config.py</font>`
    - <font style="color:#000000;">通过 </font>`<font style="color:#000000;">--train-bin</font>`<font style="color:#000000;"> 参数指定各小组自行处理后的训练数据路径。  </font>
+ <font style="color:#000000;">模型与预训练关键参数见 cs336-basics/cs336_basics/train_config.py，统一按此版本不用修改，关键配置如下：</font>
    - Architecture：`d_model=768, d_ff=2048, num_layers=12, num_heads=12`
    - Tokenizer：GPT-2，vocab size 为 50257
    - `train_batch_size=128, train_steps=100000, context_length=512`
    - Learning Rate：`1e-3`，1% warmup ratio
    - Weight Decay：`0.1`
    - `eval_interval=2000, eval_iterations=1000`
    - **<font style="color:#DF2A3F;">若 80GB 显存不足，由后续统一调整 batch size。</font>**
+ <font style="color:#000000;">预训练数据：1000 个 CC WET 数据，约 86G，需要自行加工处理，格式参考 Valid 数据</font>
    - <font style="color:#000000;">原始 CC 数据包含很大比例 harmful contents，如色情内容等，在查看数据细节时请</font><font style="color:#df2a3f;">额外注意这一点</font>
    - nlp_course/commoncrawl/CC-MAIN-2024-51-wet-100g/ 下已存放了 1000 个 <font style="color:#000000;">CC WET 文件（</font>_<font style="color:#DF2A3F;">存放位置视机器</font>_<font style="color:#000000;">）</font>
+ <font style="color:#000000;">Valid 数据：以处理存至 nlp_course/paloma/paloma_c4_100_domain.bin（</font>_<font style="color:#DF2A3F;">存放位置视机器</font>_<font style="color:#000000;">）</font>
    - 使用 GPT-2 Tokenizer 对每篇文档进行编码。
    - 不同文档拼接为一个连续的长序列，使用 `<|endoftext|>`（Token ID 为 50256）分隔。
    - 预训练数据采用相同的编码及分隔方式，以 `np.uint16` 类型存储为 `.bin` 二进制文件。
+ <font style="color:#000000;"> 建议通读</font>**<font style="color:#000000;">官方 Assignment</font>**<font style="color:#000000;"> 文档，重点关注语言识别、敏感信息处理、有害内容过滤、数据质量过滤、精确去重及 MinHash 近似去重等相关内容。  </font>
+ <font style="color:#000000;">评估方式：提交 wandb 记录（带 logs 明细），按最后 8 个 valid loss 的评估作为打分依据</font>



```python

from pathlib import Path
from omegaconf import OmegaConf


from dataclasses import dataclass, field


from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

@dataclass
class PathsConfig:
    train_bin: Path = MISSING
    valid_bin: Path = MISSING
    model_output: Path = MISSING


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    context_length: int = 512
    d_model: int = 768
    d_ff: int = 2048  # floor(d_model * 8/3 / 64) * 64
    num_layers: int = 12
    num_heads: int = 12
    rope_theta: float | None = 10000.0


@dataclass
class TrainingConfig:
    seed: int = 0
    dtype: str = "bfloat16"
    train_batch_size: int = 128
    eval_batch_size: int = "${training.train_batch_size}"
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
    # Experiment tracking
    logger_backend: str = "swanlab"  # "wandb" or "swanlab"
    experiment_name: str = "group_01"
    
    # Weights & Biases
    wandb_project: str | None = "assignment4-data"
    wandb_entity: str | None = None
    
    # SwanLab
    swanlab_project: str = "assignment4-data"
    swanlab_workspace: str | None = None
    swanlab_mode: str = "offline"  # "online" or "offline"
    swanlab_logdir: str = "./swanlog"
    
    # Logging
    log_interval: int = 20
    save_checkpoints: bool = False

@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def register_configs():
    OmegaConf.register_new_resolver("eval", eval)
    cs = ConfigStore.instance()
    cs.store(group="training", name="base_training", node=TrainingConfig)
    cs.store(group="model", name="base_model", node=ModelConfig)
    cs.store(group="paths", name="base_paths", node=PathsConfig)
    cs.store(name="base_config", node=Config)
```

```python
from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    starting_idxs = torch.randint(len(dataset) - context_length, (batch_size,))
    x = torch.stack([
            torch.from_numpy((dataset[i : i + context_length]).astype(np.int64))
            for i in starting_idxs
    ])  # fmt: skip
    y = torch.stack(
        [
            torch.from_numpy((dataset[i + 1 : i + 1 + context_length]).astype(np.int64))
            for i in starting_idxs
        ]
    )  # fmt: skip
    if "cuda" in device:
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y
```

# 提交
提交完整的 W&B 或 SwanLab 实验记录（带 logs 明细），包含 Training Loss、Validation Loss、Learning Rate 及完整训练配置。以最后 8 次 Validation Loss（`eval_loss`）的算术平均值作为评分依据。
