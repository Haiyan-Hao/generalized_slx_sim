"""
Data Utilities for Generalized SIM-SLX Model

这个模块提供了一些便捷的工具函数，用于与 Generalized_SIM_SLX 模型一起使用处理后的春节迁移数据。
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from typing import Dict, List, Tuple, Optional
from spring_festival_data_processor import SpringFestivalDataProcessor


def quick_load_spring_data(years: Optional[List[int]] = None, 
                          device: str = 'cpu') -> Dict:
    """
    快速加载春节迁移数据
    
    Args:
        years: 要加载的年份列表，默认加载所有可用年份
        device: PyTorch设备
        
    Returns:
        为Generalized SLX模型准备的数据字典
    """
    base_path = "/Users/ziyingsheng/Desktop/deep-learning/Variational Inference/baiduqianxi"
    processor = SpringFestivalDataProcessor(base_path, device=device)
    return processor.prepare_for_generalized_slx(years=years)


def reshape_for_sim_model(migration_tensor: torch.Tensor) -> torch.Tensor:
    """
    将迁移张量从 (1, T, n, n) 重塑为 SIM 模型所需的格式 (T*n*n,)
    
    Args:
        migration_tensor: 形状为 (1, T, n, n) 的迁移张量
        
    Returns:
        形状为 (T*n*n,) 的扁平化张量
    """
    # 移除批次维度并重新排列为 (T, n*n)，然后扁平化
    T, n, _ = migration_tensor.shape[1:]
    reshaped = migration_tensor.squeeze(0).reshape(T, n*n).transpose(0, 1).reshape(-1)
    return reshaped


def create_time_features(dates: List, device: str = 'cpu') -> torch.Tensor:
    """
    从日期列表创建时间特征
    
    Args:
        dates: 日期列表
        device: PyTorch设备
        
    Returns:
        时间特征张量，包含：
        - 月份 (1-12)
        - 日期 (1-31) 
        - 星期几 (0-6)
        - 是否周末 (0/1)
    """
    features = []
    for date in dates:
        month = date.month
        day = date.day
        weekday = date.weekday()
        is_weekend = 1 if weekday >= 5 else 0
        features.append([month, day, weekday, is_weekend])
    
    return torch.tensor(features, dtype=torch.float32, device=device)


def analyze_migration_patterns(data: Dict) -> Dict:
    """
    分析迁移模式
    
    Args:
        data: 包含迁移数据的字典
        
    Returns:
        分析结果字典
    """
    migration_tensor = data['y']  # (1, T, n, n)
    dates = data['dates']
    province_names = data['province_names']
    
    # 移除批次维度
    flows = migration_tensor.squeeze(0)  # (T, n, n)
    T, n, _ = flows.shape
    
    analysis = {}
    
    # 时间序列分析
    daily_total_flows = flows.sum(dim=(1, 2))  # 每日总流量
    analysis['daily_totals'] = daily_total_flows.cpu().numpy()
    analysis['peak_day_index'] = int(daily_total_flows.argmax())
    analysis['peak_day'] = dates[analysis['peak_day_index']]
    analysis['min_day_index'] = int(daily_total_flows.argmin())
    analysis['min_day'] = dates[analysis['min_day_index']]
    
    # 地区分析
    region_out_flows = flows.sum(dim=(0, 2))  # 每个地区的总流出量
    region_in_flows = flows.sum(dim=(0, 1))   # 每个地区的总流入量
    region_net_flows = region_in_flows - region_out_flows  # 净流入量
    
    analysis['top_outflow_regions'] = []
    analysis['top_inflow_regions'] = []
    analysis['top_net_inflow_regions'] = []
    
    for i in range(min(5, n)):  # 前5个地区
        out_idx = int(region_out_flows.argsort(descending=True)[i])
        in_idx = int(region_in_flows.argsort(descending=True)[i])
        net_idx = int(region_net_flows.argsort(descending=True)[i])
        
        analysis['top_outflow_regions'].append({
            'region': province_names[out_idx],
            'outflow': float(region_out_flows[out_idx])
        })
        
        analysis['top_inflow_regions'].append({
            'region': province_names[in_idx],
            'inflow': float(region_in_flows[in_idx])
        })
        
        analysis['top_net_inflow_regions'].append({
            'region': province_names[net_idx],
            'net_inflow': float(region_net_flows[net_idx])
        })
    
    return analysis


def visualize_migration_data(data: Dict, save_path: Optional[str] = None):
    """
    可视化迁移数据
    
    Args:
        data: 包含迁移数据的字典
        save_path: 保存图片的路径（可选）
    """
    migration_tensor = data['y'].squeeze(0)  # 移除批次维度 (T, n, n)
    dates = data['dates']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('春节迁移数据分析', fontsize=16, fontweight='bold')
    
    # 1. 每日总流量时间序列
    daily_totals = migration_tensor.sum(dim=(1, 2)).cpu().numpy()
    axes[0, 0].plot(range(len(daily_totals)), daily_totals, 'b-', linewidth=2)
    axes[0, 0].set_title('每日总迁移流量')
    axes[0, 0].set_xlabel('天数')
    axes[0, 0].set_ylabel('总流量')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 第一天的迁移矩阵热图
    first_day_flows = migration_tensor[0].cpu().numpy()
    im1 = axes[0, 1].imshow(first_day_flows, cmap='YlOrRd', aspect='auto')
    axes[0, 1].set_title(f'第一天迁移矩阵 ({dates[0].strftime("%Y-%m-%d")})')
    axes[0, 1].set_xlabel('目的地区域')
    axes[0, 1].set_ylabel('出发地区域')
    plt.colorbar(im1, ax=axes[0, 1])
    
    # 3. 平均迁移矩阵热图
    avg_flows = migration_tensor.mean(dim=0).cpu().numpy()
    im2 = axes[1, 0].imshow(avg_flows, cmap='YlOrRd', aspect='auto')
    axes[1, 0].set_title('平均迁移矩阵')
    axes[1, 0].set_xlabel('目的地区域')
    axes[1, 0].set_ylabel('出发地区域')
    plt.colorbar(im2, ax=axes[1, 0])
    
    # 4. 流量分布直方图
    all_flows = migration_tensor.cpu().numpy().flatten()
    axes[1, 1].hist(all_flows[all_flows > 0], bins=50, alpha=0.7, color='skyblue')
    axes[1, 1].set_title('非零流量分布')
    axes[1, 1].set_xlabel('流量值')
    axes[1, 1].set_ylabel('频次')
    axes[1, 1].set_yscale('log')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图片已保存到: {save_path}")
    
    plt.show()


def prepare_for_model_training(data: Dict, 
                              test_ratio: float = 0.2,
                              random_seed: int = 42) -> Tuple[Dict, Dict]:
    """
    为模型训练准备训练集和测试集
    
    Args:
        data: 包含迁移数据的字典
        test_ratio: 测试集比例
        random_seed: 随机种子
        
    Returns:
        (训练数据字典, 测试数据字典)
    """
    torch.manual_seed(random_seed)
    
    migration_tensor = data['y']  # (1, T, n, n)
    T = migration_tensor.shape[1]
    
    # 计算分割点
    split_point = int(T * (1 - test_ratio))
    
    # 分割数据
    train_tensor = migration_tensor[:, :split_point]
    test_tensor = migration_tensor[:, split_point:]
    
    # 创建训练数据字典
    train_data = data.copy()
    train_data['y'] = train_tensor
    train_data['dates'] = data['dates'][:split_point]
    train_data['num_periods'] = split_point
    
    # 创建测试数据字典
    test_data = data.copy()
    test_data['y'] = test_tensor
    test_data['dates'] = data['dates'][split_point:]
    test_data['num_periods'] = T - split_point
    
    print(f"数据分割完成:")
    print(f"  训练集: {train_tensor.shape} ({split_point} 个时间步)")
    print(f"  测试集: {test_tensor.shape} ({T - split_point} 个时间步)")
    
    return train_data, test_data


def export_to_csv(data: Dict, output_dir: str):
    """
    将数据导出为CSV格式，便于外部分析
    
    Args:
        data: 包含迁移数据的字典
        output_dir: 输出目录
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    migration_tensor = data['y'].squeeze(0).cpu().numpy()  # (T, n, n)
    dates = data['dates']
    province_names = data['province_names']
    
    # 导出每日矩阵
    for t, date in enumerate(dates):
        matrix_df = pd.DataFrame(
            migration_tensor[t], 
            index=province_names, 
            columns=province_names
        )
        filename = f"migration_matrix_{date.strftime('%Y%m%d')}.csv"
        filepath = os.path.join(output_dir, filename)
        matrix_df.to_csv(filepath)
    
    # 导出汇总统计
    summary_data = {
        'date': [d.strftime('%Y-%m-%d') for d in dates],
        'total_flow': migration_tensor.sum(axis=(1, 2)).tolist(),
        'max_flow': migration_tensor.max(axis=(1, 2)).tolist(),
        'mean_flow': migration_tensor.mean(axis=(1, 2)).tolist()
    }
    
    summary_df = pd.DataFrame(summary_data)
    summary_path = os.path.join(output_dir, 'daily_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    
    print(f"数据已导出到: {output_dir}")
    print(f"  - {len(dates)} 个每日矩阵文件")
    print(f"  - 1 个汇总统计文件")


# 便捷的使用示例
def demo_usage():
    """
    演示如何使用这些工具函数
    """
    print("=== 春节迁移数据处理演示 ===\n")
    
    # 1. 快速加载数据
    print("1. 加载数据...")
    data = quick_load_spring_data(years=[2025])  # 只加载2025年数据
    
    # 2. 分析迁移模式
    print("\n2. 分析迁移模式...")
    analysis = analyze_migration_patterns(data)
    
    print(f"峰值流量日: {analysis['peak_day'].strftime('%Y-%m-%d')}")
    print(f"最低流量日: {analysis['min_day'].strftime('%Y-%m-%d')}")
    print("\n流出量最大的地区:")
    for region_info in analysis['top_outflow_regions'][:3]:
        print(f"  - {region_info['region']}: {region_info['outflow']:.2f}")
    
    # 3. 准备训练数据
    print("\n3. 准备训练数据...")
    train_data, test_data = prepare_for_model_training(data, test_ratio=0.2)
    
    # 4. 可视化（仅在jupyter notebook中使用）
    print("\n4. 数据可视化已准备就绪（调用 visualize_migration_data 函数）")
    
    print("\n=== 演示完成 ===")


if __name__ == "__main__":
    demo_usage()
