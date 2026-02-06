#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试SIM和SLX模型的完整运行
"""

from integrated_model_runner import IntegratedModelRunner

def test_all_models():
    """测试SIM、SLX和广义SLX模型"""
    print("=== 测试所有空间交互模型完整运行 ===")
    
    # 创建运行器（不排除内部流）
    runner = IntegratedModelRunner(device="cpu", exclude_intra_flows=False)
    
    try:
        # 加载数据
        print("1. 加载数据...")
        runner.load_auxiliary_data()
        runner.load_migration_data([2023])  # 只加载一年数据进行快速测试
        
        # 整合数据
        print("2. 整合数据...")
        runner.integrate_data()
        
        # 运行SIM模型
        print("3. 运行SIM模型...")
        sim_results = runner.run_sim_model(num_epochs=50, learning_rate=0.01)
        
        # 运行SLX模型
        print("4. 运行SLX模型...")
        slx_results = runner.run_slx_model(num_epochs=50, learning_rate=0.01)
        
        # 运行广义SLX模型
        print("5. 运行广义SLX模型...")
        g_slx_results = runner.run_g_slx_model(num_epochs=50, learning_rate=0.02, alpha=1.0)
        
        # 比较结果
        print("6. 模型结果比较...")
        runner.compare_models()
        runner.print_detailed_results()
        
        # 详细的结果对比
        print("\n" + "="*70)
        print("                    模型性能对比")
        print("="*70)
        
        results = {
            'SIM': sim_results,
            'SLX': slx_results,
            'G-SLX': g_slx_results
        }
        
        best_elbo = max(results[name]['final_elbo'] for name in results)
        
        for model_name, result in results.items():
            elbo = result['final_elbo']
            time = result['training_time']
            performance = elbo / best_elbo * 100
            
            print(f"{model_name}模型:")
            print(f"  最终ELBO: {elbo:.4f}")
            print(f"  训练时间: {time:.2f}秒")
            print(f"  相对性能: {performance:.1f}%")
            print()
        
        # 判断最佳模型
        best_model = max(results.items(), key=lambda x: x[1]['final_elbo'])
        print(f"🏆 最佳模型: {best_model[0]} (ELBO: {best_model[1]['final_elbo']:.4f})")
        
        # 保存结果
        runner.save_results("./all_models_results.pt")
        
        print("\n✅ 所有模型测试成功完成！")
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_all_models()
