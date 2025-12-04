# REINFORCE 记忆策略训练

## 🎯 简介

使用 **REINFORCE** 算法训练重要性评分网络，比 Joint PPO 简单得多：

- ✅ 只训练记忆策略（Actor 独立）
- ✅ 简单的策略梯度（不需要 value function）
- ✅ 易于实现和调试
- ✅ 内存占用小

## 🆚 对比

| 方法 | 复杂度 | 内存 | 训练稳定性 |
|------|--------|------|------------|
| **启发式信用分配** | ⭐ | 最小 | 最稳定 |
| **REINFORCE** | ⭐⭐ | 小 | 稳定 |
| **Joint PPO** | ⭐⭐⭐⭐⭐ | 大 | 不稳定 |

## 📊 工作原理

### REINFORCE 算法

```python
# 1. 收集 Episode
for step in episode:
    importance = importance_scorer(state, action, reward)
    store_memory_with_importance(importance)
    log_probs.append(log_prob(importance))

# 2. 计算 Return
episode_reward = check_success()  # 1.0 or 0.0

# 3. 策略梯度更新
loss = -∑ log_prob * (Return - baseline)
optimizer.step()
```

### 与启发式信用分配的关系

- **启发式**: 直接调整重要性（importance *= 1.2）
- **REINFORCE**: 训练网络学习预测重要性

两者可以结合：
1. 先用启发式快速迭代
2. 再用 REINFORCE 微调网络

## 🚀 使用方法

### 方式 1: 配置文件

```yaml
# verl/trainer/config/ppo_trainer.yaml
memory:
  type: learnable
  importance_scorer_type: neural  # 必须用神经网络
  
  # 信用分配（快速迭代）
  enable_credit_assignment: true
  
  # REINFORCE 训练（可选，微调网络）
  enable_reinforce_training: true
  reinforce_learning_rate: 1e-4
  reinforce_baseline_type: running  # none, mean, running
  reinforce_batch_size: 8
```

### 方式 2: Python 代码

```python
from agent_system.memory import (
    LearnableMemoryBank, 
    MemoryConfig,
    MemoryREINFORCETrainer
)
from agent_system.memory.networks import NeuralImportanceScorer

# 1. 创建神经网络重要性评分器
scorer = NeuralImportanceScorer(
    state_dim=128,
    action_dim=64,
    hidden_dims=[256, 128]
)

# 2. 创建记忆库
config = MemoryConfig(
    importance_scorer_type='neural',  # 必须用神经网络
    enable_credit_assignment=True,     # 启发式更新
    enable_reinforce_training=True,    # REINFORCE训练
)
memory = LearnableMemoryBank(config)
memory.reset(batch_size=8)

# 3. 创建 REINFORCE 训练器
trainer = MemoryREINFORCETrainer(
    importance_scorer=scorer,
    learning_rate=1e-4,
    baseline_type='running'
)

# 4. 训练循环
trajectories = []
episode_rewards = []

for episode in range(num_episodes):
    # 收集 trajectory（需要记录 log probs）
    traj = {'memory_log_probs': []}
    
    for step in range(max_steps):
        # 存储记忆
        memory.store_with_importance(record)
        
        # 检索记忆
        contexts = memory.fetch(5)
        
        # 记录 log prob（如果使用 REINFORCE）
        # traj['memory_log_probs'].append(log_prob)
    
    # Episode 结束
    success = check_success()
    episode_reward = 1.0 if success else 0.0
    
    # 方法 A: 启发式信用分配（简单快速）
    memory.update_importance_based_on_usage(success)
    
    # 方法 B: REINFORCE 训练（可选，精细调优）
    if traj['memory_log_probs']:
        trajectories.append(traj)
        episode_rewards.append(episode_reward)
    
    # 批量更新（每 8 个 episode）
    if len(trajectories) >= 8:
        stats = trainer.batch_update(trajectories, episode_rewards)
        print(f"REINFORCE loss: {stats['loss']:.4f}")
        trajectories = []
        episode_rewards = []
```

## 🔧 训练策略

### 策略 1: 纯启发式（推荐新手）

```yaml
memory:
  importance_scorer_type: heuristic  # 不用神经网络
  enable_credit_assignment: true
  enable_reinforce_training: false
```

**优点**: 简单、稳定、快速  
**缺点**: 不够灵活

### 策略 2: 启发式 + REINFORCE（推荐）

```yaml
memory:
  importance_scorer_type: neural
  enable_credit_assignment: true      # 先用启发式
  enable_reinforce_training: true     # 再用 REINFORCE 微调
```

**优点**: 结合两者优点  
**缺点**: 需要调参

### 策略 3: 纯 REINFORCE

```yaml
memory:
  importance_scorer_type: neural
  enable_credit_assignment: false
  enable_reinforce_training: true
```

**优点**: 端到端可学习  
**缺点**: 训练慢，需要更多数据

## 📈 预期效果

### 训练曲线

```
Episode   | Heuristic | +REINFORCE
----------|-----------|------------
0-100     | 60%       | 60%
100-200   | 65%       | 67%  ← REINFORCE 开始优化
200-300   | 68%       | 72%  ← 继续改进
300+      | 70%       | 75%  ← 收敛
```

### 记忆效率

- **启发式**: 自动淘汰无用记忆
- **+REINFORCE**: 学习更精细的重要性评分
- **结果**: 记忆利用率提升 10-20%

## 🎯 实现细节

### Log Probability 计算

```python
# 方法 1: Gaussian 分布（简单）
def compute_log_prob(predicted_importance, actual_importance):
    variance = 0.1
    log_prob = -0.5 * ((actual_importance - predicted_importance) / variance) ** 2
    return log_prob

# 方法 2: Beta 分布（更精确，但复杂）
from torch.distributions import Beta
def compute_log_prob(predicted_importance):
    alpha, beta = importance_scorer.get_beta_params()
    dist = Beta(alpha, beta)
    log_prob = dist.log_prob(predicted_importance)
    return log_prob
```

### Baseline 选择

```python
# "none" - 无 baseline（高方差）
baseline = 0

# "mean" - 当前batch的平均 return
baseline = returns.mean()

# "running" - 指数移动平均（推荐）
baseline = 0.9 * baseline + 0.1 * current_return
```

## ⚠️ 注意事项

### 1. 需要神经网络评分器

```python
# ✅ 正确
config = MemoryConfig(
    importance_scorer_type='neural',
    enable_reinforce_training=True
)

# ❌ 错误 - heuristic 不是神经网络
config = MemoryConfig(
    importance_scorer_type='heuristic',
    enable_reinforce_training=True  # 无效
)
```

### 2. 需要记录 log probabilities

REINFORCE 需要记录每个决策的 log probability，这需要在 `store_with_importance()` 时计算并保存。

### 3. 训练稳定性

- 使用 baseline 减少方差
- 使用 gradient clipping（max_norm=1.0）
- 批量更新（8-16 episodes）比单个更新稳定

### 4. 学习率

```python
# 太大：训练不稳定
learning_rate = 1e-3

# 推荐：稳定收敛
learning_rate = 1e-4

# 太小：训练太慢
learning_rate = 1e-5
```

## 📝 总结

| 功能 | 状态 | 说明 |
|------|------|------|
| 启发式信用分配 | ✅ 完成 | 简单快速 |
| REINFORCE 训练 | ✅ 可用 | 精细优化 |
| Joint PPO | ❌ 不实现 | 太复杂 |

**推荐流程**:
1. 先用启发式信用分配验证想法（几小时）
2. 如果效果好，再加 REINFORCE 微调（几天）
3. 不需要 Joint PPO（太复杂）

---

**核心思想**: 简单的 REINFORCE 足够了，不需要复杂的 PPO！

