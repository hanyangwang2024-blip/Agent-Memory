# 可学习记忆系统使用指南

## 📋 目录

1. [快速开始](#快速开始)
2. [系统架构](#系统架构)
3. [配置说明](#配置说明)
4. [使用示例](#使用示例)
5. [API 参考](#api-参考)
6. [最佳实践](#最佳实践)
7. [故障排查](#故障排查)

---

## 快速开始

### 最简单的使用方式

```bash
# 使用默认的 SimpleMemory（向后兼容）
bash examples/grpo_trainer/run_alfworld.sh

# 使用 LearnableMemoryBank
bash examples/grpo_trainer/run_alfworld_learnable_memory.sh
```

### 5 分钟上手

1. **在配置文件中启用**：

编辑 `verl/trainer/config/ppo_trainer.yaml`：
```yaml
memory:
  type: learnable
  max_memory_size: 50
  importance_scorer_type: heuristic
  track_statistics: true
```

2. **或在命令行中启用**：

```bash
python3 -m verl.trainer.main_ppo \
    +memory.type=learnable \
    +memory.max_memory_size=50 \
    +memory.importance_scorer_type=heuristic \
    # ... 其他参数 ...
```

3. **在代码中使用**：

```python
from agent_system.memory import LearnableMemoryBank, MemoryConfig

config = MemoryConfig(max_memory_size=50)
memory = LearnableMemoryBank(config)
memory.reset(batch_size=8)

# 存储记忆
memory.store_with_importance(
    {'text_obs': ['obs1', ...], 'action': ['act1', ...]},
    rewards=[1.0, ...],
    dones=[False, ...]
)

# 检索记忆
contexts, lengths = memory.fetch(history_length=5)
```

---

## 系统架构

### 核心组件

```
LearnableMemoryBank
├── ImportanceScorer (重要性评分)
│   ├── HeuristicImportanceScorer (启发式)
│   └── NeuralImportanceScorer (神经网络)
├── RAGRetriever (检索系统)
│   ├── SimpleEmbedder (文本嵌入)
│   └── Similarity Calculation (相似度计算)
└── Capacity Manager (容量管理)
    └── Deletion Policy (删除策略)
```

### 工作流程

```
1. 环境交互
   ↓
2. 存储记忆 (store_with_importance)
   ├─ 计算重要性分数
   ├─ 存储到记忆库
   └─ 容量管理（删除最不重要的）
   ↓
3. 检索记忆 (fetch)
   ├─ Recency-based（默认）
   └─ RAG-based（语义相关）
   ↓
4. 统计收集
   └─ 添加到 batch 数据
```

---

## 配置说明

### 完整配置选项

```yaml
memory:
  # ========== 基础配置 ==========
  type: learnable  # 'simple', 'search', 'learnable'
  
  # ========== 容量管理 ==========
  max_memory_size: 50  # 每个环境的最大记忆数
  deletion_ratio: 0.1  # 删除比例（未使用）
  
  # ========== 重要性评分 ==========
  importance_scorer_type: heuristic  # 'heuristic' 或 'neural'
  reward_weight: 1.0  # 奖励权重
  recency_weight: 0.1  # 新近度权重
  base_importance: 0.5  # 基础重要性
  
  # ========== RAG 检索 ==========
  use_rag_retrieval: false  # 是否启用 RAG
  embedding_dim: 10000  # 嵌入维度
  similarity_weight: 0.7  # 相似度权重
  rag_importance_weight: 0.3  # 重要性权重
  min_similarity_threshold: 0.0  # 最小相似度阈值
  
  # ========== 统计和日志 ==========
  track_statistics: true  # 跟踪详细统计
  log_deletions: false  # 记录删除事件
```

### 配置模板

#### 1. 基础配置（推荐新手）

```yaml
memory:
  type: learnable
  max_memory_size: 50
  importance_scorer_type: heuristic
  track_statistics: true
```

#### 2. 高级配置（RAG 检索）

```yaml
memory:
  type: learnable
  max_memory_size: 100
  importance_scorer_type: heuristic
  use_rag_retrieval: true
  similarity_weight: 0.7
  rag_importance_weight: 0.3
  track_statistics: true
```

#### 3. 调试配置

```yaml
memory:
  type: learnable
  max_memory_size: 20  # 小容量便于观察
  importance_scorer_type: heuristic
  track_statistics: true
  log_deletions: true  # 记录所有删除
```

---

## 使用示例

### 示例 1: 基础使用

```python
from agent_system.memory import LearnableMemoryBank, MemoryConfig

# 创建记忆
config = MemoryConfig(
    max_memory_size=50,
    importance_scorer_type='heuristic',
    track_statistics=True
)
memory = LearnableMemoryBank(config)

# 初始化
memory.reset(batch_size=4)

# 存储记忆
for step in range(10):
    record = {
        'text_obs': [f'obs_{step}_{i}' for i in range(4)],
        'action': [f'act_{step}_{i}' for i in range(4)]
    }
    rewards = [0.5, 1.0, 0.3, 0.8]
    dones = [False, False, False, False]
    
    importance_scores = memory.store_with_importance(
        record, rewards=rewards, dones=dones
    )
    print(f"Step {step}: importance={importance_scores}")

# 检索记忆
contexts, lengths = memory.fetch(history_length=5)
print(f"Retrieved {lengths[0]} memories for env 0")

# 查看统计
stats = memory.get_memory_stats()
print(f"Total memories: {stats['total_memories']}")
print(f"Total deleted: {stats['total_deleted']}")
```

### 示例 2: RAG 检索

```python
from agent_system.memory import LearnableMemoryBank, MemoryConfig

# 启用 RAG
config = MemoryConfig(
    max_memory_size=50,
    use_rag_retrieval=True,
    similarity_weight=0.7,
    rag_importance_weight=0.3
)
memory = LearnableMemoryBank(config)
memory.reset(batch_size=1)

# 存储一些记忆
memories = [
    {'text_obs': ['找到钥匙'], 'action': ['拿起钥匙']},
    {'text_obs': ['看到门'], 'action': ['走向门']},
    {'text_obs': ['打开冰箱'], 'action': ['查看冰箱']},
]

for mem in memories:
    memory.store_with_importance(mem, rewards=[0.5], dones=[False])

# RAG 检索（基于查询）
query = "使用钥匙开门"
contexts, lengths = memory.fetch(
    history_length=5,
    query=query,
    use_rag=True
)
print(f"RAG retrieval result:\n{contexts[0]}")

# 传统检索（基于新近度）
contexts, lengths = memory.fetch(
    history_length=5,
    use_rag=False
)
print(f"Recency-based result:\n{contexts[0]}")
```

### 示例 3: 在环境管理器中使用

```python
from agent_system.environments.env_manager import create_memory

# 模拟配置
class Config:
    class memory:
        type = 'learnable'
        max_memory_size = 50
        importance_scorer_type = 'heuristic'
        track_statistics = True

config = Config()

# 创建记忆（自动选择类型）
memory = create_memory(config, memory_type="simple")
print(f"Created: {type(memory).__name__}")

# 在环境管理器的 step() 中会自动调用
# memory.store_with_importance(record, rewards=rewards, dones=dones)
```

### 示例 4: 统计信息收集

```python
from agent_system.memory import LearnableMemoryBank, MemoryConfig

config = MemoryConfig(
    max_memory_size=5,  # 小容量，容易触发删除
    track_statistics=True
)
memory = LearnableMemoryBank(config)
memory.reset(batch_size=2)

# 存储多条记忆
for i in range(10):
    record = {
        'text_obs': [f'obs{i}_e0', f'obs{i}_e1'],
        'action': [f'act{i}_e0', f'act{i}_e1']
    }
    memory.store_with_importance(
        record,
        rewards=[float(i), float(i*2)],
        dones=[False, False]
    )
    
    # 获取最后一次存储的统计
    stats = memory.get_last_store_stats()
    if stats:
        print(f"Step {i}:")
        print(f"  Capacity: {stats['capacity_after']}")
        print(f"  Deleted: {stats['num_deleted']}")
        print(f"  Importance: {stats['importance_scores']}")
```

---

## API 参考

### LearnableMemoryBank

#### 初始化

```python
LearnableMemoryBank(config: Optional[MemoryConfig] = None)
```

#### 主要方法

**`reset(batch_size: int)`**
- 重置记忆，设置环境数量

**`store_with_importance(record, **kwargs) -> List[float]`**
- 存储记忆并返回重要性分数
- `kwargs`: `rewards`, `dones` 等

**`fetch(history_length, obs_key, action_key, query, use_rag) -> Tuple[List[str], List[int]]`**
- 检索记忆
- 返回：(记忆文本列表, 有效长度列表)

**`get_memory_stats() -> Dict`**
- 获取整体统计信息

**`get_last_store_stats() -> Optional[Dict]`**
- 获取最后一次存储的详细统计

**`get_trainable_parameters() -> Optional[List]`**
- 获取可训练参数（用于未来的 RL 训练）

### MemoryConfig

```python
@dataclass
class MemoryConfig:
    max_memory_size: int = 100
    importance_scorer_type: str = "heuristic"
    reward_weight: float = 0.5
    recency_weight: float = 0.1
    use_rag_retrieval: bool = False
    embedding_dim: int = 10000
    similarity_weight: float = 0.7
    rag_importance_weight: float = 0.3
    track_statistics: bool = True
    # ... 更多参数见配置文件
```

### RAGRetriever

```python
RAGRetriever(
    embedding_dim: int = 10000,
    similarity_weight: float = 0.7,
    importance_weight: float = 0.3
)
```

**主要方法**:
- `retrieve(query, memory_entries, top_k, min_similarity)`
- `retrieve_by_similarity_only(query, memory_entries, top_k)`
- `retrieve_by_importance_only(memory_entries, top_k)`

---

## 最佳实践

### 1. 选择合适的容量

```python
# 短期任务（< 20 步）
max_memory_size = 20

# 中期任务（20-50 步）
max_memory_size = 50

# 长期任务（> 50 步）
max_memory_size = 100
```

### 2. 调整重要性权重

```python
# 强调奖励
reward_weight = 1.0
recency_weight = 0.1

# 强调新近度
reward_weight = 0.5
recency_weight = 0.5

# 平衡
reward_weight = 0.7
recency_weight = 0.3
```

### 3. RAG 检索的使用场景

**适合使用 RAG**:
- 需要找到语义相关的历史经验
- 任务有明确的子目标
- 记忆库较大（> 50 条）

**不适合使用 RAG**:
- 任务依赖严格的时序
- 记忆库很小（< 10 条）
- 需要最快的检索速度

### 4. 统计跟踪

```python
# 开发/调试时
track_statistics = True
log_deletions = True

# 生产环境
track_statistics = True
log_deletions = False  # 避免日志过多
```

### 5. 性能优化

```python
# 减少嵌入维度（更快但可能不够精确）
embedding_dim = 5000

# 增加嵌入维度（更精确但更慢）
embedding_dim = 20000

# 设置相似度阈值（过滤不相关的记忆）
min_similarity_threshold = 0.3
```

---

## 故障排查

### 问题 1: 配置错误

**错误**: `Could not override 'memory.type'`

**解决方案**:
```bash
# 使用 + 前缀添加新配置
python3 -m verl.trainer.main_ppo +memory.type=learnable ...

# 或在配置文件中添加 memory 部分
```

### 问题 2: 记忆容量不足

**症状**: 大量记忆被删除，性能下降

**解决方案**:
```python
# 增加容量
max_memory_size = 100  # 从 50 增加到 100

# 或调整重要性权重，保留更多高奖励记忆
reward_weight = 1.5
```

### 问题 3: RAG 检索效果不好

**症状**: 检索到的记忆不相关

**解决方案**:
```python
# 调整权重
similarity_weight = 0.8  # 增加相似度权重
rag_importance_weight = 0.2

# 或设置阈值
min_similarity_threshold = 0.3  # 过滤低相似度

# 或使用传统检索
use_rag_retrieval = False
```

### 问题 4: 统计信息缺失

**症状**: `batch.non_tensor_batch` 中没有记忆统计

**检查**:
1. 确认使用的是 LearnableMemoryBank
2. 确认 `track_statistics=True`
3. 检查环境管理器是否调用了 `store_with_importance()`

### 问题 5: 内存使用过高

**解决方案**:
```python
# 减少容量
max_memory_size = 30

# 关闭详细统计
track_statistics = False
log_deletions = False

# 减少嵌入维度
embedding_dim = 5000
```

---

## 附录

### A. 配置文件位置

- 主配置: `verl/trainer/config/ppo_trainer.yaml`
- 示例配置: `verl/trainer/config/memory_config_example.yaml`
- 运行脚本: `examples/grpo_trainer/run_alfworld_learnable_memory.sh`

### B. 相关文档

- Step 1-6 完成报告: `STEP*_COMPLETION.md`
- 实现进度: `IMPLEMENTATION_PROGRESS.md`
- 验证脚本: `verify_step5.py`, `check_step5_status.py`

### C. 代码结构

```
agent_system/memory/
├── base.py                    # BaseMemory 接口
├── memory.py                  # SimpleMemory, SearchMemory
├── learnable_memory.py        # LearnableMemoryBank
├── config.py                  # MemoryConfig
├── rag_retriever.py           # RAG 检索系统
└── networks/
    ├── importance_net.py      # 重要性评分网络
    └── __init__.py
```

### D. 联系和支持

如有问题，请查看：
1. 相关文档和示例
2. 代码注释
3. 测试文件

---

**祝使用愉快！** 🎉

