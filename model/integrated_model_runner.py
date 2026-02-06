#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集成模型运行器 - 使用处理好的辅助数据和迁移数据运行SIM和SLX模型

这个模块：
1. 加载处理好的辅助数据（GDP、人口、位置、空间权重矩阵）
2. 加载处理好的春节迁移数据
3. 构建完整的因变量和自变量矩阵
4. 运行SIM和SLX模型进行参数估计
5. 提供模型比较和结果分析

参考：Generalized_SIM_8_SLX.ipynb

Author: AI Assistant
Date: 2024
"""

import torch
import pyro
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, List, Tuple, Optional, Union
import time
import warnings
from pathlib import Path

# 导入现有的模型求解器
from sim_solver import SIMSolver, train_sim_model
from slx_solver import SLXSolver, train_slx_model
from g_slx_solver import GSLXSolver, train_g_slx_model
from base_models import to_device, compare_models
from auxiliary_data_processor import AuxiliaryDataProcessor
from spring_festival_data_processor import SpringFestivalDataProcessor


class IntegratedModelRunner:
    """
    集成模型运行器
    
    使用处理好的辅助数据和迁移数据运行空间交互模型
    """
    
    def __init__(self, device: str = "cpu", exclude_intra_flows: bool = False):
        """
        初始化集成模型运行器
        
        Args:
            device: 计算设备 ("cpu", "cuda", "mps")
            exclude_intra_flows: 是否排除内部流
        """
        self.device = torch.device(device)
        self.exclude_intra_flows = exclude_intra_flows
        
        # MPS设备兼容性检查
        if self.device.type == 'mps':
            import os
            print("⚠️  检测到MPS设备使用")
            print("  注意：某些概率分布（如Dirichlet）在MPS上不受支持")
            print("  已自动配置CPU回退机制来处理不兼容的操作")
            # 确保设置MPS回退环境变量
            os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
        
        # 数据存储
        self.auxiliary_data = None
        self.migration_data = None
        self.integrated_data = None
        
        # 模型结果存储
        self.results = {}
        
        print(f"🚀 集成模型运行器初始化完成")
        print(f"  设备: {self.device}")
        print(f"  排除内部流: {self.exclude_intra_flows}")
    
    def load_auxiliary_data(self, data_path: Optional[str] = None) -> None:
        """
        加载辅助数据
        
        Args:
            data_path: 辅助数据文件路径，如果为None则使用默认路径
        """
        if data_path is None:
            # 根据是否排除内部流选择数据文件
            if self.exclude_intra_flows:
                data_path = "./processed_auxiliary_data_inter_only.pt"
            else:
                data_path = "./processed_auxiliary_data_with_intra.pt"
        
        print(f"正在加载辅助数据: {data_path}")
        
        if not Path(data_path).exists():
            print(f"⚠️  数据文件不存在，正在生成: {data_path}")
            self._generate_auxiliary_data(data_path)
        
        self.auxiliary_data = AuxiliaryDataProcessor.load_processed_data(data_path, device=str(self.device))
        
        print(f"✓ 辅助数据加载完成")
        print(f"  省份数量: {self.auxiliary_data['n_provinces']}")
        print(f"  时间期数: {self.auxiliary_data['T']}")
        
        if self.exclude_intra_flows:
            print(f"  区域间流数量: {self.auxiliary_data['n_inter_flows']}")
    
    def load_migration_data(self, years: List[int] = [2023, 2024], day_start: Optional[int] = None, day_end: Optional[int] = None) -> None:
        """
        加载春节迁移数据
        
        Args:
            years: 要加载的年份
            day_start: 开始天数（从1开始，包含），如果为None则从第1天开始
            day_end: 结束天数（包含），如果为None则到最后一天
        """
        print(f"正在加载春节迁移数据: {years}")
        
        if day_start is not None or day_end is not None:
            print(f"  选择天数范围: 第 {day_start or 1} 到第 {day_end or '最后'} 天")
        
        # 使用SpringFestivalDataProcessor加载数据
        base_path = "../baiduqianxi"
        processor = SpringFestivalDataProcessor(
            base_path, 
            device=str(self.device),
            exclude_intra_flows=self.exclude_intra_flows
        )
        
        self.migration_data = processor.prepare_for_generalized_slx(years=years, day_start=day_start, day_end=day_end)
        
        print(f"✓ 迁移数据加载完成")
        print(f"  数据年份: {self.migration_data['years']}")
        print(f"  时间期数: {self.migration_data['num_periods']}")
        print(f"  省份数量: {self.migration_data['num_regions']}")
        
        if self.exclude_intra_flows and 'y_inter' in self.migration_data:
            print(f"  区域间流形状: {self.migration_data['y_inter'].shape}")
    
    def _generate_auxiliary_data(self, save_path: str) -> None:
        """生成辅助数据"""
        processor = AuxiliaryDataProcessor(
            data_dir="../data",
            device=str(self.device),
            exclude_intra_flows=self.exclude_intra_flows
        )
        
        processed_data = processor.process_all_data(flow_years=[2023, 2024])
        processor.save_processed_data(processed_data, save_path)
    
    def integrate_data(self) -> Dict:
        """
        整合辅助数据和迁移数据，构建完整的模型输入
        
        Returns:
            整合后的数据字典
        """
        print("正在整合数据...")
        
        if self.auxiliary_data is None:
            raise ValueError("请先加载辅助数据")
        if self.migration_data is None:
            raise ValueError("请先加载迁移数据")
        
        # 检查数据一致性
        n_aux = self.auxiliary_data['n_provinces']
        n_mig = self.migration_data['num_regions']
        if n_aux != n_mig:
            raise ValueError(f"数据维度不一致: 辅助数据{n_aux}个省份，迁移数据{n_mig}个省份")
        
        n = n_aux
        T_aux = self.auxiliary_data['T']
        T_mig = self.migration_data['num_periods']
        
        # 构建因变量y
        # 注意：CSV文件格式是"横轴为迁出地，纵轴为目的地"
        # 所以y矩阵是 [t, destination, origin]，需要转置为 [t, origin, destination]
        # 以匹配特征向量的索引顺序 [origin, destination]
        if self.exclude_intra_flows:
            # 使用区域间流数据
            y = self.migration_data['y_inter'].squeeze(0)  # (T, n*(n-1))
            y = y.flatten()  # 展平为一维向量
            n_flows = self.auxiliary_data['n_inter_flows']
        else:
            # 使用全部流数据
            y = self.migration_data['y'].squeeze(0)  # (T, n, n) 其中 [t, dest, origin]
            # 转置为 [t, origin, destination] 以匹配特征向量的索引顺序
            y = y.transpose(1, 2)  # (T, n, n) 现在 [t, origin, destination]
            y = y.view(T_mig, n*n).flatten()  # 展平为一维向量
            n_flows = n * n
        
        # 按要求处理迁移流量：除以0.0000324以反映真实迁移流量
        y = y / 0.0000324
        print(f"  流量校正后范围: [{y.min():.2f}, {y.max():.2f}]")
        
        # 处理时间维度不匹配问题
        # 辅助数据按年份组织（T_aux期），迁移数据按日组织（T_mig期）
        # 我们需要将辅助数据扩展到迁移数据的时间维度
        
        print(f"  辅助数据时间期数: {T_aux}")
        print(f"  迁移数据时间期数: {T_mig}")
        
        # 计算每个辅助数据年份对应多少个迁移数据期
        periods_per_year = T_mig // T_aux if T_aux > 0 else T_mig
        
        # 只使用人均GDP和人口数据，不使用GDP数据
        if self.exclude_intra_flows:
            # 使用区域间流的自变量
            pop_o_base = self.auxiliary_data['pop_o_vec_inter']  # (T_aux, n*(n-1))
            pcgdp_o_base = self.auxiliary_data['pcgdp_o_vec_inter']
            pop_d_base = self.auxiliary_data['pop_d_vec_inter']
            pcgdp_d_base = self.auxiliary_data['pcgdp_d_vec_inter']
        else:
            # 使用全部流的自变量
            pop_o_base = self.auxiliary_data['pop_o_vec']  # (T_aux, n*n)
            pcgdp_o_base = self.auxiliary_data['pcgdp_o_vec']
            pop_d_base = self.auxiliary_data['pop_d_vec']
            pcgdp_d_base = self.auxiliary_data['pcgdp_d_vec']
        
        # 扩展辅助数据到迁移数据的时间维度
        # 每个年份的数据重复periods_per_year次
        pop_o_expanded = []
        pcgdp_o_expanded = []
        pop_d_expanded = []
        pcgdp_d_expanded = []
        
        for t in range(T_aux):
            for _ in range(periods_per_year):
                pop_o_expanded.append(pop_o_base[t])
                pcgdp_o_expanded.append(pcgdp_o_base[t])
                pop_d_expanded.append(pop_d_base[t])
                pcgdp_d_expanded.append(pcgdp_d_base[t])
        
        # 如果有剩余期数，使用最后一年的数据
        remaining_periods = T_mig - len(pop_o_expanded)
        if remaining_periods > 0:
            last_year_idx = T_aux - 1
            for _ in range(remaining_periods):
                pop_o_expanded.append(pop_o_base[last_year_idx])
                pcgdp_o_expanded.append(pcgdp_o_base[last_year_idx])
                pop_d_expanded.append(pop_d_base[last_year_idx])
                pcgdp_d_expanded.append(pcgdp_d_base[last_year_idx])
        
        # 转换为张量并截取到T_mig
        pop_o_vec = torch.stack(pop_o_expanded[:T_mig])
        pcgdp_o_vec = torch.stack(pcgdp_o_expanded[:T_mig])
        pop_d_vec = torch.stack(pop_d_expanded[:T_mig])
        pcgdp_d_vec = torch.stack(pcgdp_d_expanded[:T_mig])
        
        T = T_mig  # 使用迁移数据的时间维度
        
        # 展平所有自变量
        pop_o_flat = pop_o_vec.flatten()
        pcgdp_o_flat = pcgdp_o_vec.flatten()
        pop_d_flat = pop_d_vec.flatten()
        pcgdp_d_flat = pcgdp_d_vec.flatten()
        
        # 构建距离变量（使用距离矩阵）
        distance_matrix = self.auxiliary_data['distance_matrix']
        if self.exclude_intra_flows:
            # 排除内部流的距离
            inter_distances = []
            for i in range(n):
                for j in range(n):
                    if i != j:
                        inter_distances.append(distance_matrix[i, j])
            g_vec = torch.tensor(inter_distances, device=self.device)
            g_flat = g_vec.repeat(T)
        else:
            # 全部流的距离
            g_vec = distance_matrix.flatten()
            g_flat = g_vec.repeat(T)
        
        # 构建完整的自变量矩阵X
        # X包括：截距项、origin特征、destination特征、距离
        num_obs = len(y)
        X = torch.ones(num_obs, 6, device=self.device)  # 6个特征：截距、2个origin、2个destination、距离
        X[:, 1] = pop_o_flat        # Origin 人口
        X[:, 2] = pcgdp_o_flat      # Origin 人均GDP
        X[:, 3] = pop_d_flat        # Destination 人口
        X[:, 4] = pcgdp_d_flat      # Destination 人均GDP
        X[:, 5] = g_flat            # 距离
        
        # 对数化处理
        # 对因变量进行对数化（加一个小值避免log(0)）
        y_log = torch.log(y + 1e-8)
        
        # 对自变量进行对数化
        X_log = X.clone()
        for i in range(1, X.shape[1]):  # 跳过截距项
            X_log[:, i] = torch.log(X[:, i] + 1e-8)  # 加小值避免log(0)
        
        # 不进行标准化，直接使用对数化后的数据
        y_processed = y_log
        X_processed = X_log
        
        print(f"  对数化后因变量范围: [{y_log.min():.4f}, {y_log.max():.4f}]")
        print(f"  对数化后自变量统计: 均值范围=[{X_log[:, 1:].mean(dim=0).min():.4f}, {X_log[:, 1:].mean(dim=0).max():.4f}]")
        
        # 构建空间权重矩阵
        if self.exclude_intra_flows:
            W_o = self.auxiliary_data['W_o_inter']
            W_d = self.auxiliary_data['W_d_inter']
        else:
            W_o = self.auxiliary_data['W_o']
            W_d = self.auxiliary_data['W_d']
        
        # 扩展空间权重矩阵到时间维度
        # 由于空间权重矩阵是静态的，我们为每个时间期重复相同的矩阵
        # 避免创建过大的矩阵，改为存储原始矩阵和重复次数信息
        # W_o_expanded = torch.block_diag(*[W_o for _ in range(T)])
        # W_d_expanded = torch.block_diag(*[W_d for _ in range(T)])
        
        # 存储权重矩阵信息，避免内存溢出
        weight_matrix_info = {
            'W_o_base': W_o,                    # 基础权重矩阵
            'W_d_base': W_d,                    # 基础权重矩阵
            'T': T,                             # 时间期数
            'n': n,                             # 省份数量
            'n_flows': n_flows                  # 流数量
        }
        
        # 计算扩展后的矩阵维度信息（不实际创建矩阵）
        expanded_dim = W_o.shape[0] * T
        print(f"  权重矩阵扩展信息:")
        print(f"    基础矩阵维度: {W_o.shape}")
        print(f"    扩展后维度: {expanded_dim} × {expanded_dim}")
        print(f"    理论内存需求: {expanded_dim * expanded_dim * 4 / (1024**3):.2f} GiB")
        print(f"    注意: 实际矩阵未创建，避免内存溢出")
        
        self.integrated_data = {
            'y': y,                          # 原始因变量
            'y_log': y_log,                  # 对数化因变量
            'y_processed': y_processed,      # 处理后的因变量（对数化，无标准化）
            'X': X,                          # 原始自变量矩阵
            'X_log': X_log,                  # 对数化自变量矩阵
            'X_processed': X_processed,      # 处理后的自变量矩阵（对数化，无标准化）
            'g': g_flat,                     # 距离变量
            'W_o': W_o,                      # 基础Origin权重矩阵
            'W_d': W_d,                      # 基础Destination权重矩阵
            'weight_matrix_info': weight_matrix_info,  # 权重矩阵信息
            'num_obs': num_obs,              # 观测数量
            'num_features': X.shape[1],      # 特征数量
            'T': T,                          # 时间期数
            'n': n,                          # 省份数量
            'n_flows': n_flows,              # 流数量
            'exclude_intra_flows': self.exclude_intra_flows,
            'device': str(self.device),
            'feature_names': ['intercept', 'log_pop_o', 'log_pcgdp_o', 'log_pop_d', 'log_pcgdp_d', 'log_distance']
        }
        
        print(f"✓ 数据整合完成")
        print(f"  观测数量: {num_obs}")
        print(f"  特征数量: {X.shape[1]}")
        print(f"  时间期数: {T}")
        print(f"  因变量范围: [{y.min():.2f}, {y.max():.2f}]")
        
        return self.integrated_data
    
    def run_sim_model(self, num_epochs: int = 1000, learning_rate: float = 0.01) -> Dict:
        """
        运行SIM模型
        
        Args:
            num_epochs: 训练轮数
            learning_rate: 学习率
            
        Returns:
            SIM模型结果
        """
        print("\n=== 运行SIM模型 ===")
        
        if self.integrated_data is None:
            raise ValueError("请先整合数据")
        
        start_time = time.time()
        
        # 直接使用SIM求解器，绕过预处理器
        from sim_solver import SIMSolver
        solver = SIMSolver(device=str(self.device))
        
        # 手动准备数据
        prepared_data = {
            'y': self.integrated_data['y_processed'],
            'X': self.integrated_data['X_processed'],
            'num_regions': self.integrated_data['n'],
            'num_periods': self.integrated_data['T'],
            'num_obs': self.integrated_data['num_obs']
        }
        
        # 执行训练
        elbo_history, parameters = solver.train(
            data=prepared_data,
            lr=learning_rate, 
            num_iterations=num_epochs, 
            verbose=True
        )
        
        # 获取结果
        results = {
            'final_elbo': elbo_history[-1] if elbo_history else 0.0,
            'elbo_history': elbo_history,
            'parameters': parameters
        }
        
        results['training_time'] = time.time() - start_time
        results['model_type'] = 'SIM'
        results['data_info'] = {
            'num_obs': self.integrated_data['num_obs'],
            'num_features': self.integrated_data['num_features'],
            'exclude_intra_flows': self.exclude_intra_flows
        }
        
        self.results['SIM'] = results
        
        print(f"✓ SIM模型训练完成")
        print(f"  训练时间: {results['training_time']:.2f}秒")
        print(f"  最终ELBO: {results['final_elbo']:.4f}")
        
        return results
    
    def run_slx_model(self, num_epochs: int = 1000, learning_rate: float = 0.01) -> Dict:
        """
        运行SLX模型
        
        Args:
            num_epochs: 训练轮数
            learning_rate: 学习率
            
        Returns:
            SLX模型结果
        """
        print("\n=== 运行SLX模型 ===")
        
        if self.integrated_data is None:
            raise ValueError("请先整合数据")
        
        start_time = time.time()
        
        # 直接使用SLX求解器，绕过预处理器，使用8-最近邻
        from slx_solver import SLXSolver
        solver = SLXSolver(device=str(self.device), k_neighbors=8)
        
        # 计算空间滞后项
        X = self.integrated_data['X_processed']
        W_o = self.integrated_data['W_o']
        W_d = self.integrated_data['W_d']
        
        # 获取权重矩阵信息
        weight_info = self.integrated_data['weight_matrix_info']
        n = weight_info['n']
        T = weight_info['T']
        
        print(f"  权重矩阵维度: {W_o.shape}")
        print(f"  特征矩阵维度: {X.shape}")
        print(f"  时间期数: {T}, 省份数量: {n}")
        
        # 重新组织特征矩阵以匹配权重矩阵
        # 将X从(T*n_flows, features)重新组织为(n_flows, T*features)
        if self.exclude_intra_flows:
            n_flows = n * (n - 1)  # 区域间流数量
        else:
            n_flows = n * n  # 所有流数量
            
        # 重塑X矩阵：从(T*n_flows, features)到(n_flows, T*features)
        X_reshaped = X.view(T, n_flows, -1)  # (T, n_flows, features)
        X_reshaped = X_reshaped.permute(1, 0, 2)  # (n_flows, T, features)
        X_reshaped = X_reshaped.reshape(n_flows, -1)  # (n_flows, T*features)
        
        # 对Origin特征做空间滞后（只对当前期的特征）
        # 取第一个时间期的特征进行空间滞后计算
        X_o_current = X[:n_flows, 1:3]  # 第一个时间期的Origin特征
        WX_o = torch.matmul(W_o, X_o_current)  # (n_flows, 2)
        
        # 对Destination特征做空间滞后
        X_d_current = X[:n_flows, 3:5]  # 第一个时间期的Destination特征
        WX_d = torch.matmul(W_d, X_d_current)  # (n_flows, 2)
        
        # 将空间滞后项扩展到所有时间期
        WX_o_expanded = WX_o.repeat(T, 1)  # (T*n_flows, 2)
        WX_d_expanded = WX_d.repeat(T, 1)  # (T*n_flows, 2)
        
        # 构建SLX的X矩阵: [intercept, X_o, X_d, WX_o, WX_d, distance]
        X_slx = torch.cat([
            X[:, [0]],      # 截距
            X[:, 1:3],      # Origin特征
            X[:, 3:5],      # Destination特征 
            WX_o_expanded,  # Origin空间滞后
            WX_d_expanded,  # Destination空间滞后
            X[:, [5]]       # 距离
        ], dim=1)
        
        # 手动准备数据
        prepared_data = {
            'y': self.integrated_data['y_processed'],
            'X': X_slx,
            'num_regions': self.integrated_data['n'],
            'num_periods': self.integrated_data['T'],
            'num_obs': self.integrated_data['num_obs'],
            'W_o': W_o,
            'W_d': W_d
        }
        
        # 执行训练
        elbo_history, parameters = solver.train(
            data=prepared_data,
            lr=learning_rate, 
            num_iterations=num_epochs, 
            verbose=True
        )
        
        # 获取结果
        results = {
            'final_elbo': elbo_history[-1] if elbo_history else 0.0,
            'elbo_history': elbo_history,
            'parameters': parameters
        }
        
        results['training_time'] = time.time() - start_time
        results['model_type'] = 'SLX'
        results['data_info'] = {
            'num_obs': self.integrated_data['num_obs'],
            'num_features': self.integrated_data['num_features'],
            'exclude_intra_flows': self.exclude_intra_flows
        }
        
        self.results['SLX'] = results
        
        print(f"✓ SLX模型训练完成")
        print(f"  训练时间: {results['training_time']:.2f}秒")
        print(f"  最终ELBO: {results['final_elbo']:.4f}")
        
        return results
    
    def run_g_slx_model(self, num_epochs: int = 1000, learning_rate: float = 0.02, 
                        alpha: float = 1.0) -> Dict:
        """
        运行广义SLX模型
        
        Args:
            num_epochs: 训练轮数
            learning_rate: 学习率
            alpha: Dirichlet先验的浓度参数
            
        Returns:
            训练结果
        """
        print(f"\n=== 运行广义SLX模型 ===")
        
        if self.integrated_data is None:
            raise ValueError("请先整合数据")
        
        start_time = time.time()
        
        # 获取mask矩阵（从辅助数据中）
        mask_matrix = self.auxiliary_data['mask_matrix']
        
        # 计算每期的观测数量
        n = self.integrated_data['n']
        T = self.integrated_data['T']
        if self.exclude_intra_flows:
            num_obs_per_period = n * (n - 1)  # 区域间流
        else:
            num_obs_per_period = n * n  # 所有流
            
        # 准备广义SLX模型数据
        g_slx_data = {
            'y': self.integrated_data['y_processed'],
            'X': self.integrated_data['X_processed'],
            'num_regions': n,
            'num_periods': T,
            'num_obs': num_obs_per_period,
            'alpha': alpha,
            'exclude_intra_flows': self.exclude_intra_flows
        }
        
        # 使用便捷函数训练模型
        solver = train_g_slx_model(
            data=g_slx_data,
            mask_matrix=mask_matrix,
            lr=learning_rate,
            num_iterations=num_epochs,
            device=str(self.device),
            alpha=alpha,
            verbose=True
        )
        
        # 获取结果
        results = solver.get_results()
        results['training_time'] = time.time() - start_time
        results['data_info'] = {
            'num_obs': self.integrated_data['num_obs'],
            'num_features': self.integrated_data['num_features'],
            'T': self.integrated_data['T'],
            'n': self.integrated_data['n'],
            'exclude_intra_flows': self.exclude_intra_flows
        }
        
        # 存储结果
        self.results['G-SLX'] = results
        
        print(f"✓ 广义SLX模型训练完成")
        print(f"  训练时间: {results['training_time']:.2f}秒")
        print(f"  最终ELBO: {results['final_elbo']:.4f}")
        
        return results
    
    def run_all_models(self, num_epochs: int = 1000, learning_rate: float = 0.01) -> Dict:
        """
        运行所有模型并比较
        
        Args:
            num_epochs: 训练轮数
            learning_rate: 学习率
            
        Returns:
            所有模型结果
        """
        print("\n🚀 开始运行所有模型...")
        
        # 运行SIM模型
        sim_results = self.run_sim_model(num_epochs, learning_rate)
        
        # 运行SLX模型
        slx_results = self.run_slx_model(num_epochs, learning_rate)
        
        # 运行广义SLX模型
        g_slx_results = self.run_g_slx_model(num_epochs, learning_rate * 1.5)  # 稍高的学习率
        
        # 比较模型
        self.compare_models()
        
        return self.results
    
    def compare_models(self) -> None:
        """比较模型结果"""
        print("\n=== 模型比较 ===")
        
        if not self.results:
            print("⚠️  没有模型结果可比较")
            return
        
        # 打印模型性能比较
        for model_name, results in self.results.items():
            print(f"\n{model_name}模型:")
            print(f"  ELBO: {results['final_elbo']:.4f}")
            print(f"  训练时间: {results['training_time']:.2f}秒")
            print(f"  参数数量: {len(results.get('parameters', {}))}")
    
    def visualize_results(self, save_path: str = "./integrated_model_results.png") -> None:
        """
        可视化模型结果
        
        Args:
            save_path: 保存路径
        """
        if not self.results:
            print("⚠️  没有模型结果可可视化")
            return
        
        print(f"正在生成结果可视化图表...")
        
        n_models = len(self.results)
        fig, axes = plt.subplots(2, n_models, figsize=(5*n_models, 8))
        
        if n_models == 1:
            axes = axes.reshape(2, 1)
        
        for i, (model_name, results) in enumerate(self.results.items()):
            # 训练曲线
            if 'elbo_history' in results:
                axes[0, i].plot(results['elbo_history'])
                axes[0, i].set_title(f'{model_name} Training ELBO')
                axes[0, i].set_xlabel('Epoch')
                axes[0, i].set_ylabel('ELBO')
                axes[0, i].grid(True)
            
            # 参数估计
            if 'parameters' in results:
                params = results['parameters']
                param_names = list(params.keys())
                param_values = [float(params[name]) for name in param_names]
                
                axes[1, i].bar(range(len(param_names)), param_values)
                axes[1, i].set_title(f'{model_name} Parameter Estimates')
                axes[1, i].set_xlabel('Parameters')
                axes[1, i].set_ylabel('Estimate')
                axes[1, i].set_xticks(range(len(param_names)))
                axes[1, i].set_xticklabels(param_names, rotation=45)
                axes[1, i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✓ 结果可视化已保存: {save_path}")
    
    def print_detailed_results(self) -> None:
        """打印详细结果"""
        print("\n" + "="*60)
        print("                   详细模型结果")
        print("="*60)
        
        if self.integrated_data:
            print(f"\n数据信息:")
            print(f"  观测数量: {self.integrated_data['num_obs']}")
            print(f"  特征数量: {self.integrated_data['num_features']}")
            print(f"  时间期数: {self.integrated_data['T']}")
            print(f"  省份数量: {self.integrated_data['n']}")
            print(f"  排除内部流: {self.integrated_data['exclude_intra_flows']}")
            print(f"  特征名称: {self.integrated_data['feature_names']}")
        
        for model_name, results in self.results.items():
            print(f"\n{model_name}模型结果:")
            print(f"  最终ELBO: {results['final_elbo']:.6f}")
            print(f"  训练时间: {results['training_time']:.2f}秒")
            
            if 'parameters' in results:
                print(f"  参数估计:")
                for param_name, param_value in results['parameters'].items():
                    try:
                        if hasattr(param_value, 'numel') and param_value.numel() == 1:
                            # 单元素张量
                            print(f"    {param_name}: {param_value.item():.6f}")
                        elif hasattr(param_value, 'numel') and param_value.numel() > 1:
                            # 多元素张量，显示形状和一些统计信息
                            print(f"    {param_name}: shape={param_value.shape}, mean={param_value.mean().item():.6f}")
                        else:
                            print(f"    {param_name}: {param_value}")
                    except:
                        print(f"    {param_name}: {type(param_value).__name__} (无法显示值)")
    
    def save_results(self, save_path: str = "./integrated_model_results.pt") -> None:
        """
        保存模型结果
        
        Args:
            save_path: 保存路径
        """
        save_data = {
            'results': self.results,
            'integrated_data_info': {
                'num_obs': self.integrated_data['num_obs'],
                'num_features': self.integrated_data['num_features'],
                'T': self.integrated_data['T'],
                'n': self.integrated_data['n'],
                'exclude_intra_flows': self.integrated_data['exclude_intra_flows'],
                'feature_names': self.integrated_data['feature_names']
            } if self.integrated_data else None,
            'device': str(self.device)
        }
        
        torch.save(save_data, save_path)
        print(f"✓ 模型结果已保存: {save_path}")


def main():
    """示例用法"""
    print("=== 集成模型运行器示例 ===")
    
    # 选择设备
    device = "cpu"  # 可改为 "cuda" 或 "mps"
    
    # 示例1: 包含内部流的模型
    print("\n1. 运行包含内部流的模型:")
    runner1 = IntegratedModelRunner(device=device, exclude_intra_flows=False)
    
    # 加载数据
    runner1.load_auxiliary_data()
    runner1.load_migration_data([2023, 2024])
    
    # 整合数据
    runner1.integrate_data()
    
    # 运行模型（使用较少轮数快速测试）
    runner1.run_all_models(num_epochs=100, learning_rate=0.01)
    
    # 显示结果
    runner1.print_detailed_results()
    runner1.visualize_results("./results_with_intra.png")
    runner1.save_results("./results_with_intra.pt")
    
    print("\n" + "="*80)
    
    # 示例2: 排除内部流的模型
    print("\n2. 运行排除内部流的模型:")
    runner2 = IntegratedModelRunner(device=device, exclude_intra_flows=True)
    
    # 加载数据
    runner2.load_auxiliary_data()
    runner2.load_migration_data([2023, 2024])
    
    # 整合数据
    runner2.integrate_data()
    
    # 运行模型（使用较少轮数快速测试）
    runner2.run_all_models(num_epochs=100, learning_rate=0.01)
    
    # 显示结果
    runner2.print_detailed_results()
    runner2.visualize_results("./results_inter_only.png")
    runner2.save_results("./results_inter_only.pt")
    
    print("\n✅ 所有模型运行完成！")


if __name__ == "__main__":
    main()
