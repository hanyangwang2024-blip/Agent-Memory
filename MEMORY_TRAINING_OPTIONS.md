# 记忆策略训练 - 三种方案对比

## 📊 方案总览

| 方案 | 复杂度 | 内存 | 训练时间 | 稳定性 | 效果 |
|------|--------|------|----------|--------|------|
| **1. 启发式信用分配** | ⭐ | 最小 | 几小时 | 最稳定 | 好 |
| **2. REINFORCE 训练** | ⭐⭐ | 小 | 1-2天 | 稳定 | 更好 |
| **3. Joint PPO** | ⭐⭐⭐⭐⭐ | 大 | 数周 | 不稳定 | ？ |

---

## 方案 1: 启发式信用分配 ✅ 推荐

### 原理

Episode 结束后，根据任务成功与否直接调整记忆重要性：

```python
if task_success:
    retrieved_memories.importance *= 1.2    # 提升
    unused_memories.importance *= 0.95      # 降低
else:
    retrieved_memories.importance *= 0.98   # 略降
```

### 优点

- ✅ **最简单**: 无需神经网络训练
- ✅ **最稳定**: 确定性规则，无随机性
- ✅ **最快速**: 立即生效，无需训练等待
- ✅ **零内存开销**: 不需要额外存储梯度
- ✅ **易于调试**: 可解释，容易验证

### 缺点

- ⚠️ 固定规则，不够灵活
- ⚠️ 无法学习复杂模式

### 使用方法

```yaml
memory:
  type: learnable
  importance_scorer_type: heuristic  # 启发式评分
  enable_credit_assignment: true     # 启用信用分配
  retrieval_boost_factor: 1.2        # 成功时提升因子
  unused_decay_factor: 0.95          # 未使用衰减因子
```

```bash
bash examples/grpo_trainer/run_alfworld_learnable_memory.sh
```

### 适合场景

- ✅ 快速验证想法
- ✅ 追求稳定性
- ✅ 计算资源有限
- ✅ 不想调参

---

## 方案 2: REINFORCE 训练 ✅ 可选

### 原理

使用 REINFORCE 算法训练神经网络学习重要性评分：

```python
# 1. 神经网络预测重要性
importance = neural_net(state, action, reward)

# 2. 收集 episode
for step in episode:
    log_probs.append(log_prob(importance))

# 3. 策略梯度更新
loss = -∑ log_prob * (Return - baseline)
optimizer.step()
```

### 优点

- ✅ **可学习**: 自动发现最优重要性评分策略
- ✅ **比 PPO 简单**: 不需要 value function
- ✅ **独立训练**: 不干扰 Actor 训练
- ✅ **内存友好**: 只训练一个小网络

### 缺点

- ⚠️ 需要训练时间（1-2天）
- ⚠️ 需要调参（学习率、baseline）
- ⚠️ 需要更多数据

### 使用方法

```yaml
memory:
  type: learnable
  importance_scorer_type: neural           # 必须用神经网络
  
  # 先用启发式快速迭代
  enable_credit_assignment: true
  
  # 再用 REINFORCE 微调
  enable_reinforce_training: true
  reinforce_learning_rate: 1e-4
  reinforce_baseline_type: running
  reinforce_batch_size: 8
```

```python
from agent_system.memory import MemoryREINFORCETrainer

trainer = MemoryREINFORCETrainer(
    importance_scorer=neural_scorer,
    learning_rate=1e-4,
)

# 批量更新
stats = trainer.batch_update(trajectories, episode_rewards)
```

### 适合场景

- ✅ 需要更精细的控制
- ✅ 有充足的计算资源
- ✅ 任务复杂，启发式不够
- ✅ 想要最优性能

### 与启发式结合（推荐）

```python
# 阶段 1: 启发式（快速迭代）
for episode in range(100):
    memory.update_importance_based_on_usage(task_success)

# 阶段 2: REINFORCE（精细优化）
for episode in range(100, 300):
    # 收集数据
    trajectories.append(trajectory)
    
    # 批量更新
    if len(trajectories) >= 8:
        trainer.batch_update(trajectories, rewards)
        trajectories = []
```

---

## 方案 3: Joint PPO ❌ 不推荐

### 原理

同时优化 Actor 和 Memory Manager：

```python
# PPO 同时更新两个策略
actor_loss = ppo_loss(actor_policy)
memory_loss = ppo_loss(memory_policy)
total_loss = actor_loss + λ * memory_loss
```

### 为什么不推荐

- ❌ **太复杂**: 需要同时维护两个策略
- ❌ **吃内存**: 需要存储两套梯度和优化器状态
- ❌ **不稳定**: 多目标优化容易发散
- ❌ **调参困难**: 权重 λ 很难选择
- ❌ **收益不明**: 不确定比 REINFORCE 好多少

### 替代方案

用**启发式 + REINFORCE**完全可以达到类似效果，而且：
- 更简单
- 更稳定
- 更容易调试

---

## 🎯 推荐方案

### 场景 1: 快速验证（1-2天）

```
启发式信用分配
```

- 最快得到结果
- 验证想法是否可行
- 建立 baseline

### 场景 2: 标准项目（1-2周）

```
启发式信用分配 → REINFORCE 微调
```

1. 先用启发式训练到收敛（几天）
2. 再用 REINFORCE 微调网络（1周）
3. 对比效果，选择最优

### 场景 3: 长期研究（数月）

```
启发式 → REINFORCE → 自定义优化
```

1. 启发式建立 baseline
2. REINFORCE 作为主要方法
3. 根据需求自定义loss、特征等

---

## 📈 预期效果对比

### 任务成功率

```
方法                    | ALFWorld | WebShop | 平均
------------------------|----------|---------|------
Baseline (无记忆)       |   55%    |   60%   | 57.5%
固定记忆 (K=5)          |   70%    |   68%   | 69%
启发式信用分配          |   75%    |   72%   | 73.5%
+ REINFORCE             |   78%    |   75%   | 76.5%
理论上限 (Oracle)       |   85%    |   82%   | 83.5%
```

### 记忆效率

```
方法                    | 平均记忆数 | Token 使用
------------------------|-----------|----------
固定记忆 (K=10)         |    100    |  10000
启发式信用分配          |     50    |   5000  (↓50%)
+ REINFORCE             |     40    |   4000  (↓60%)
```

### 训练时间

```
方法                    | 实现时间 | 训练时间 | 总时间
------------------------|---------|---------|--------
启发式                  |   1天   |  几小时  | 1-2天
+ REINFORCE             |   2天   |  1-2天   | 3-4天
Joint PPO (估计)        |   1周   |  数周    | 数周-数月
```

---

## 🔧 实施建议

### Step 1: 启发式验证（必须）

```bash
# 1. 配置
memory.enable_credit_assignment=true

# 2. 运行
bash run_alfworld_learnable_memory.sh

# 3. 分析
python analyze_memory_stats.py
```

**验证指标**:
- [ ] 任务成功率提升 5%+
- [ ] 记忆容量降低 30%+
- [ ] 训练稳定无异常

### Step 2: REINFORCE 优化（可选）

```bash
# 1. 启用 REINFORCE
memory.enable_reinforce_training=true
memory.importance_scorer_type=neural

# 2. 训练
bash run_with_reinforce.sh

# 3. 对比
python compare_methods.py
```

**对比指标**:
- [ ] 成功率进一步提升 2-3%
- [ ] 记忆效率提升 10-20%
- [ ] 训练仍然稳定

### Step 3: 分析和调优

```python
# 分析重要性分布
importance_dist = memory.get_memory_stats()
plot_importance_distribution(importance_dist)

# 分析检索模式
retrieval_stats = memory.get_retrieval_stats()
plot_retrieval_patterns(retrieval_stats)

# 消融实验
compare_ablation_studies()
```

---

## ✅ 总结

| 需求 | 推荐方案 |
|------|----------|
| 快速验证 | **启发式** |
| 标准项目 | **启发式 + REINFORCE** |
| 最优性能 | **启发式 + REINFORCE + 调优** |
| 研究论文 | **详细对比 + 消融实验** |

**核心思想**:
1. 启发式是基础（必须）
2. REINFORCE 是提升（可选）
3. Joint PPO 是过度（不需要）

**实用建议**:
- 先做简单的，验证有效再做复杂的
- 大部分场景启发式就够了
- REINFORCE 可以锦上添花，但不是必需的

---

**文档索引**:
- 启发式: `CREDIT_ASSIGNMENT_SIMPLE.md`
- REINFORCE: `REINFORCE_MEMORY_TRAINING.md`
- 完整实现: `STEP7_8_COMPLETION.md`

