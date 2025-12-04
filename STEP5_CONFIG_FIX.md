# Step 5 配置修复说明

## 问题

运行 `run_alfworld_learnable_memory.sh` 时出现错误：
```
Could not override 'memory.type'.
To append to your config use +memory.type=learnable
Key 'memory' is not in struct
```

## 原因

OmegaConf 配置结构中没有定义 `memory` 键，无法直接覆盖。

## 解决方案

### 方案 1: 使用 `+` 前缀（推荐，无需修改配置文件）

在命令行参数前添加 `+` 前缀，表示添加新配置：

```bash
python3 -m verl.trainer.main_ppo \
    # ... 其他参数 ...
    +memory.type=learnable \
    +memory.max_memory_size=50 \
    +memory.importance_scorer_type=heuristic \
    +memory.reward_weight=1.0 \
    +memory.recency_weight=0.1 \
    +memory.track_statistics=true \
    # ... 其他参数 ...
```

### 方案 2: 在配置文件中添加 memory 配置（已完成）

已在 `verl/trainer/config/ppo_trainer.yaml` 中添加了默认的 memory 配置：

```yaml
memory:
  type: simple  # Options: 'simple', 'search', 'learnable'
  max_memory_size: 50
  importance_scorer_type: heuristic
  reward_weight: 1.0
  recency_weight: 0.1
  track_statistics: false
```

添加后，可以直接使用（无需 `+` 前缀）：

```bash
python3 -m verl.trainer.main_ppo \
    # ... 其他参数 ...
    memory.type=learnable \
    memory.max_memory_size=50 \
    # ... 其他参数 ...
```

## 更新后的脚本

`run_alfworld_learnable_memory.sh` 现在应该可以正常工作了。

如果仍然遇到问题，请使用方案 1（添加 `+` 前缀）。

