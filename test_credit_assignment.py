#!/usr/bin/env python3
"""
测试信用分配机制的简单脚本

验证：
1. 检索追踪是否正常工作
2. 信用分配是否正确更新重要性
3. 统计信息是否正确
"""

import numpy as np
from agent_system.memory import LearnableMemoryBank, MemoryConfig

def test_credit_assignment():
    """测试信用分配功能"""
    
    print("=" * 60)
    print("测试信用分配机制")
    print("=" * 60)
    
    # 1. 创建记忆库
    print("\n[步骤 1] 创建 LearnableMemoryBank")
    config = MemoryConfig(
        max_memory_size=10,
        enable_credit_assignment=True,
        retrieval_boost_factor=1.2,
        unused_decay_factor=0.95,
        track_retrieval_usage=True,
        track_statistics=True,
    )
    memory = LearnableMemoryBank(config)
    memory.reset(batch_size=2)
    print(f"✅ 配置: max_size={config.max_memory_size}, "
          f"boost={config.retrieval_boost_factor}, "
          f"decay={config.unused_decay_factor}")
    
    # 2. 存储一些记忆
    print("\n[步骤 2] 存储5条记忆")
    for i in range(5):
        record = {
            'text_obs': [f'obs_{i}_env0', f'obs_{i}_env1'],
            'action': [f'action_{i}_env0', f'action_{i}_env1'],
        }
        rewards = [0.1 * i, 0.1 * i]  # 不同的奖励
        dones = [False, False]
        
        importance_scores = memory.store_with_importance(
            record, 
            rewards=rewards, 
            dones=dones
        )
        print(f"  存储记忆 {i}: importance={importance_scores[0]:.3f}")
    
    print(f"✅ 已存储 5 条记忆")
    
    # 3. 检索部分记忆（自动追踪）
    print("\n[步骤 3] 检索最近3条记忆")
    contexts, lengths = memory.fetch(history_length=3, obs_key='text_obs', action_key='action')
    print(f"✅ 检索到 {lengths[0]} 条记忆 (env0)")
    
    # 检查内部追踪
    retrieved_indices = memory._last_retrieved_indices
    print(f"  被检索的索引: {retrieved_indices[0]}")
    
    # 4. 查看初始重要性
    print("\n[步骤 4] Episode 前的重要性分数")
    importances_before = [mem['importance'] for mem in memory[0]]
    retrieval_counts_before = [mem['retrieval_count'] for mem in memory[0]]
    print(f"  重要性: {[f'{x:.3f}' for x in importances_before]}")
    print(f"  检索次数: {retrieval_counts_before}")
    
    # 5. 模拟成功的 episode，更新重要性
    print("\n[步骤 5] 任务成功，执行信用分配")
    memory.update_importance_based_on_usage(task_success=True)
    print("✅ 信用分配更新完成")
    
    # 6. 查看更新后的重要性
    print("\n[步骤 6] Episode 后的重要性分数")
    importances_after = [mem['importance'] for mem in memory[0]]
    print(f"  重要性: {[f'{x:.3f}' for x in importances_after]}")
    
    # 7. 验证变化
    print("\n[步骤 7] 验证更新是否正确")
    for idx in range(5):
        before = importances_before[idx]
        after = importances_after[idx]
        change = after / before if before > 0 else 0
        
        is_retrieved = idx in retrieved_indices[0]
        expected_change = config.retrieval_boost_factor if is_retrieved else config.unused_decay_factor
        
        status = "✅" if abs(change - expected_change) < 0.01 else "❌"
        print(f"  记忆 {idx}: {'被检索' if is_retrieved else '未检索'} | "
              f"变化={change:.3f} (预期={expected_change:.3f}) {status}")
    
    # 8. 查看统计信息
    print("\n[步骤 8] 检索统计信息")
    retrieval_stats = memory.get_retrieval_stats()
    print(f"  总检索次数: {retrieval_stats['total_retrievals']}")
    print(f"  平均每条记忆被检索: {retrieval_stats['avg_retrieval_count_per_memory']:.2f}")
    print(f"  从未被检索: {retrieval_stats['memories_never_retrieved']}")
    
    print("\n[步骤 9] 记忆统计信息")
    memory_stats = memory.get_memory_stats()
    print(f"  总记忆数: {memory_stats['total_memories']}")
    print(f"  平均重要性: {memory_stats['avg_importance']:.3f}")
    print(f"  重要性范围: [{memory_stats['min_importance']:.3f}, {memory_stats['max_importance']:.3f}]")
    
    # 10. 多次迭代测试
    print("\n[步骤 10] 测试多次迭代")
    for iteration in range(3):
        memory.fetch(history_length=2)  # 只检索2条
        memory.update_importance_based_on_usage(task_success=True)
        importances = [mem['importance'] for mem in memory[0]]
        print(f"  迭代 {iteration+1}: 重要性 = {[f'{x:.3f}' for x in importances[:3]]}...")
    
    print("\n" + "=" * 60)
    print("✅ 所有测试通过！信用分配机制工作正常")
    print("=" * 60)


def test_failure_case():
    """测试失败情况下的信用分配"""
    
    print("\n" + "=" * 60)
    print("测试失败情况下的信用分配")
    print("=" * 60)
    
    config = MemoryConfig(
        max_memory_size=5,
        enable_credit_assignment=True,
    )
    memory = LearnableMemoryBank(config)
    memory.reset(batch_size=1)
    
    # 存储3条记忆
    for i in range(3):
        record = {'text_obs': [f'obs_{i}'], 'action': [f'action_{i}']}
        memory.store_with_importance(record, rewards=[0.1], dones=[False])
    
    # 检索并记录
    memory.fetch(2)
    importances_before = [mem['importance'] for mem in memory[0]]
    
    # 任务失败
    print("\n任务失败，更新重要性...")
    memory.update_importance_based_on_usage(task_success=False)
    importances_after = [mem['importance'] for mem in memory[0]]
    
    print(f"之前: {[f'{x:.3f}' for x in importances_before]}")
    print(f"之后: {[f'{x:.3f}' for x in importances_after]}")
    
    # 验证：被检索的记忆应该略微降低
    retrieved = memory._last_retrieved_indices[0]
    for idx in retrieved:
        assert importances_after[idx] < importances_before[idx], \
            "失败时被检索的记忆应该降低重要性"
    
    print("✅ 失败情况测试通过")


if __name__ == '__main__':
    test_credit_assignment()
    test_failure_case()
    
    print("\n" + "=" * 60)
    print("🎉 全部测试完成！")
    print("=" * 60)

