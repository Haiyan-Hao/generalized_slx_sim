"""
空间权重矩阵可视化模块
用于对比SLX模型的8-最近邻矩阵和广义SLX模型估计的W1、W2矩阵
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from typing import Dict, Optional, Tuple
import warnings

# 导入基础模块
from base_models import create_adjacency_matrix_from_distance
from auxiliary_data_processor import AuxiliaryDataProcessor


def create_8nn_matrix(distance_matrix: torch.Tensor) -> torch.Tensor:
    """
    创建8-最近邻矩阵（与SLX模型使用的相同）
    
    Args:
        distance_matrix: 距离矩阵 (n x n)
        
    Returns:
        8-最近邻矩阵，行归一化
    """
    # 使用与SLX模型相同的函数
    adjacency_matrix = create_adjacency_matrix_from_distance(distance_matrix, k_neighbors=8)
    
    # 行归一化
    row_sums = adjacency_matrix.sum(dim=1, keepdim=True)
    row_sums[row_sums == 0] = 1.0  # 避免除零
    normalized_matrix = adjacency_matrix / row_sums
    
    return normalized_matrix


def visualize_weight_matrices_comparison(slx_8nn_matrix: torch.Tensor, 
                                       g_slx_W1: torch.Tensor, 
                                       g_slx_W2: torch.Tensor,
                                       region_names: Optional[list] = None,
                                       save_path: Optional[str] = None,
                                       figsize: Tuple[int, int] = (18, 6)) -> None:
    """
    对比可视化SLX模型的8-最近邻矩阵和广义SLX模型的W1、W2矩阵
    
    Args:
        slx_8nn_matrix: SLX模型使用的8-最近邻矩阵 (n x n)
        g_slx_W1: 广义SLX模型估计的W1矩阵 (n x n)
        g_slx_W2: 广义SLX模型估计的W2矩阵 (n x n)
        region_names: 区域名称列表，可选
        save_path: 保存路径，可选
        figsize: 图像大小
    """
    # 转换为numpy数组用于可视化
    if torch.is_tensor(slx_8nn_matrix):
        slx_8nn = slx_8nn_matrix.cpu().numpy()
    else:
        slx_8nn = slx_8nn_matrix
        
    if torch.is_tensor(g_slx_W1):
        w1 = g_slx_W1.cpu().numpy()
    else:
        w1 = g_slx_W1
        
    if torch.is_tensor(g_slx_W2):
        w2 = g_slx_W2.cpu().numpy()
    else:
        w2 = g_slx_W2
    
    num_regions = slx_8nn.shape[0]
    
    # 设置图像
    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(1, 5, width_ratios=[1, 1, 1, 0.08, 0.08])
    
    # 设置色彩映射和范围
    vmin, vmax = 0, max(slx_8nn.max(), w1.max(), w2.max())
    
    # 1. SLX模型的8-最近邻矩阵
    ax1 = fig.add_subplot(gs[0])
    ax1.set_title("SLX SIM\n8-Nearest Neighbor Matrix", fontsize=12, fontweight='bold')
    # ax1.set_xlabel("Origin Region")
    # ax1.set_ylabel("Destination Region")
    im1 = ax1.imshow(slx_8nn, cmap="Blues", vmin=vmin, vmax=vmax, interpolation="nearest")
    
    # 添加坐标轴标签
    if region_names is not None and len(region_names) <= 31:
        ax1.set_xticks(range(num_regions))
        ax1.set_yticks(range(num_regions))
        ax1.set_xticklabels(region_names, rotation=45, ha='right', fontsize=8)
        ax1.set_yticklabels(region_names, fontsize=8)
    else:
        ax1.set_xticks(range(0, num_regions, max(1, num_regions // 10)))
        ax1.set_yticks(range(0, num_regions, max(1, num_regions // 10)))
    
    # 2. 广义SLX模型的W1矩阵
    ax2 = fig.add_subplot(gs[1])
    ax2.set_title("Generalized SLX SIM\nEstimated W1 Matrix", fontsize=12, fontweight='bold')
    # ax2.set_xlabel("Origin Region")
    # ax2.set_ylabel("Destination Region")
    im2 = ax2.imshow(w1, cmap="Reds", vmin=vmin, vmax=vmax, interpolation="nearest")
    
    # 添加坐标轴标签
    if region_names is not None and len(region_names) <= 31:
        ax2.set_xticks(range(num_regions))
        ax2.set_yticks(range(num_regions))
        ax2.set_xticklabels(region_names, rotation=45, ha='right', fontsize=8)
        ax2.set_yticklabels(region_names, fontsize=8)
    else:
        ax2.set_xticks(range(0, num_regions, max(1, num_regions // 10)))
        ax2.set_yticks(range(0, num_regions, max(1, num_regions // 10)))
    
    # 3. 广义SLX模型的W2矩阵
    ax3 = fig.add_subplot(gs[2])
    ax3.set_title("Generalized SLX SIM\nEstimated W2 Matrix", fontsize=12, fontweight='bold')
    # ax3.set_xlabel("Origin Region")
    # ax3.set_ylabel("Destination Region")
    im3 = ax3.imshow(w2, cmap="Reds", vmin=vmin, vmax=vmax, interpolation="nearest")
    
    # 添加坐标轴标签
    if region_names is not None and len(region_names) <= 31:
        ax3.set_xticks(range(num_regions))
        ax3.set_yticks(range(num_regions))
        ax3.set_xticklabels(region_names, rotation=45, ha='right', fontsize=8)
        ax3.set_yticklabels(region_names, fontsize=8)
    else:
        ax3.set_xticks(range(0, num_regions, max(1, num_regions // 10)))
        ax3.set_yticks(range(0, num_regions, max(1, num_regions // 10)))
    
    # 4. SLX 4-NN矩阵的色标
    cax1 = fig.add_subplot(gs[3])
    cbar1 = fig.colorbar(im1, cax=cax1)
    cbar1.set_label("SLX 4-NN Weight", fontsize=10)
    
    # 5. 广义SLX矩阵的色标
    cax2 = fig.add_subplot(gs[4])
    cbar2 = fig.colorbar(im2, cax=cax2)  # 使用W1的色标作为代表
    cbar2.set_label("G-SLX Weight", fontsize=10)
    
    plt.tight_layout()
    
    # 添加统计信息
    # fig.suptitle("Spatial Weight Matrix Comparison: SLX vs Generalized SLX", 
    #              fontsize=14, fontweight='bold', y=0.98)
    
    # 打印统计信息
    print("📊 权重矩阵对比统计:")
    print(f"   SLX 4-NN 非零元素数: {(slx_8nn > 0.01).sum()}")
    print(f"   G-SLX W1 非零元素数: {(w1 > 0.01).sum()}")
    print(f"   G-SLX W2 非零元素数: {(w2 > 0.01).sum()}")
    print(f"   SLX 4-NN 最大权重: {slx_8nn.max():.4f}")
    print(f"   G-SLX W1 最大权重: {w1.max():.4f}")
    print(f"   G-SLX W2 最大权重: {w2.max():.4f}")
    print(f"   SLX 4-NN 稀疏度: {(slx_8nn < 0.01).mean():.3f}")
    print(f"   G-SLX W1 稀疏度: {(w1 < 0.01).mean():.3f}")
    print(f"   G-SLX W2 稀疏度: {(w2 < 0.01).mean():.3f}")
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"可视化图像已保存到: {save_path}")
    
    plt.show()


def visualize_weight_difference_heatmaps(slx_8nn_matrix: torch.Tensor, 
                                       g_slx_W1: torch.Tensor, 
                                       g_slx_W2: torch.Tensor,
                                       region_names: Optional[list] = None,
                                       save_path: Optional[str] = None,
                                       figsize: Tuple[int, int] = (15, 5)) -> None:
    """
    可视化权重矩阵之间的差异
    
    Args:
        slx_8nn_matrix: SLX模型的4-最近邻矩阵
        g_slx_W1: 广义SLX模型的W1矩阵
        g_slx_W2: 广义SLX模型的W2矩阵
        region_names: 区域名称列表
        save_path: 保存路径
        figsize: 图像大小
    """
    # 转换为numpy数组
    if torch.is_tensor(slx_8nn_matrix):
        slx_8nn = slx_8nn_matrix.cpu().numpy()
    else:
        slx_8nn = slx_8nn_matrix
        
    if torch.is_tensor(g_slx_W1):
        w1 = g_slx_W1.cpu().numpy()
    else:
        w1 = g_slx_W1
        
    if torch.is_tensor(g_slx_W2):
        w2 = g_slx_W2.cpu().numpy()
    else:
        w2 = g_slx_W2
    
    # 计算差异
    diff_w1_slx = w1 - slx_8nn
    diff_w2_slx = w2 - slx_8nn
    
    num_regions = slx_8nn.shape[0]
    
    # 设置图像
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # 设置差异的色彩范围
    max_diff = max(abs(diff_w1_slx).max(), abs(diff_w2_slx).max())
    vmin, vmax = -max_diff, max_diff
    
    # 1. W1与SLX 4-NN的差异
    im1 = axes[0].imshow(diff_w1_slx, cmap="RdBu_r", vmin=vmin, vmax=vmax, interpolation="nearest")
    axes[0].set_title("W1 - 4-NN\n(Difference)", fontsize=12, fontweight='bold')
    # axes[0].set_xlabel("Origin Region")
    # axes[0].set_ylabel("Destination Region")
    
    # 2. W2与SLX 4-NN的差异
    im2 = axes[1].imshow(diff_w2_slx, cmap="RdBu_r", vmin=vmin, vmax=vmax, interpolation="nearest")
    axes[1].set_title("W2 - 4-NN\n(Difference)", fontsize=12, fontweight='bold')
    # axes[1].set_xlabel("Origin Region")
    # axes[1].set_ylabel("Destination Region")
    
    # 3. W1与W2的差异
    diff_w1_w2 = w1 - w2
    im3 = axes[2].imshow(diff_w1_w2, cmap="RdBu_r", vmin=-abs(diff_w1_w2).max(), 
                        vmax=abs(diff_w1_w2).max(), interpolation="nearest")
    axes[2].set_title("W1 - W2\n(Difference)", fontsize=12, fontweight='bold')
    # axes[2].set_xlabel("Origin Region")
    # axes[2].set_ylabel("Destination Region")
    
    # 设置坐标轴
    for ax in axes:
        if region_names is not None and len(region_names) <= 31:
            ax.set_xticks(range(num_regions))
            ax.set_yticks(range(num_regions))
            ax.set_xticklabels(region_names, rotation=45, ha='right', fontsize=8)
            ax.set_yticklabels(region_names, fontsize=8)
        else:
            ax.set_xticks(range(0, num_regions, max(1, num_regions // 10)))
            ax.set_yticks(range(0, num_regions, max(1, num_regions // 10)))
    
    # 添加色标
    cbar = plt.colorbar(im1, ax=axes, orientation='horizontal', pad=0.35, shrink=0.8)
    cbar.set_label("Weight Difference", fontsize=12)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.35)
    
    # 打印差异统计
    print("📊 权重矩阵差异统计:")
    print(f"   |W1 - SLX 4-NN| 最大差异: {abs(diff_w1_slx).max():.4f}")
    print(f"   |W2 - SLX 4-NN| 最大差异: {abs(diff_w2_slx).max():.4f}")
    print(f"   |W1 - W2| 最大差异: {abs(diff_w1_w2).max():.4f}")
    print(f"   W1 vs SLX均方根误差: {np.sqrt(np.mean(diff_w1_slx**2)):.4f}")
    print(f"   W2 vs SLX均方根误差: {np.sqrt(np.mean(diff_w2_slx**2)):.4f}")
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"差异可视化图像已保存到: {save_path}")
    
    plt.show()


def load_and_visualize_model_comparison(model_results_path: str,
                                      auxiliary_data_path: str = None,
                                      save_comparison_path: str = None,
                                      save_difference_path: str = None) -> None:
    """
    从保存的模型结果中加载数据并进行权重矩阵对比可视化
    
    Args:
        model_results_path: 模型结果文件路径
        auxiliary_data_path: 辅助数据路径，如果为None则使用默认路径
        save_comparison_path: 对比图保存路径
        save_difference_path: 差异图保存路径
    """
    print("🔍 加载模型结果进行权重矩阵对比可视化...")
    
    # 加载模型结果
    try:
        results = torch.load(model_results_path, map_location='cpu')
        print(f"✓ 成功加载模型结果: {model_results_path}")
    except Exception as e:
        print(f"❌ 加载模型结果失败: {e}")
        return
    
    # 检查是否包含必要的结果
    if 'slx_results' not in results or 'g_slx_results' not in results:
        print("❌ 模型结果中缺少SLX或广义SLX结果")
        return
    
    # 加载辅助数据以获取距离矩阵
    if auxiliary_data_path is None:
        auxiliary_data_path = "./processed_auxiliary_data_inter_only.pt"
    
    try:
        aux_data = torch.load(auxiliary_data_path, map_location='cpu')
        distance_matrix = aux_data['distance_matrix']
        region_names = aux_data.get('region_names', None)
        print(f"✓ 成功加载辅助数据: {auxiliary_data_path}")
    except Exception as e:
        print(f"❌ 加载辅助数据失败: {e}")
        return
    
    # 创建SLX模型的8-最近邻矩阵
    slx_8nn_matrix = create_8nn_matrix(distance_matrix)
    print("✓ 创建SLX 8-最近邻矩阵完成")
    
    # 获取广义SLX模型的W1、W2矩阵
    g_slx_results = results['g_slx_results']
    if 'W1_learned' in g_slx_results and 'W2_learned' in g_slx_results:
        g_slx_W1 = g_slx_results['W1_learned']
        g_slx_W2 = g_slx_results['W2_learned']
        print("✓ 提取广义SLX权重矩阵完成")
    else:
        print("❌ 广义SLX结果中缺少学习的权重矩阵")
        return
    
    # 进行对比可视化
    print("\n🎨 生成权重矩阵对比可视化...")
    visualize_weight_matrices_comparison(
        slx_8nn_matrix=slx_8nn_matrix,
        g_slx_W1=g_slx_W1,
        g_slx_W2=g_slx_W2,
        region_names=region_names,
        save_path=save_comparison_path
    )
    
    # 生成差异热力图
    print("\n🎨 生成权重矩阵差异可视化...")
    visualize_weight_difference_heatmaps(
        slx_8nn_matrix=slx_8nn_matrix,
        g_slx_W1=g_slx_W1,
        g_slx_W2=g_slx_W2,
        region_names=region_names,
        save_path=save_difference_path
    )
    
    print("✅ 权重矩阵对比可视化完成!")
