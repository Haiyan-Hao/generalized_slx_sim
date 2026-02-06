#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OD/DO heatmap plotting utilities (English province names)
完全照抄 od_do_generator.py 的结构和逻辑

Usage:
    from od_do_plotter import ODDOPlotter
    plotter = ODDOPlotter(output_dir)
    plotter.save_od_do_heatmaps(matrix, basename, is_weight=True)
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Tuple, Union


class ODDOPlotter:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # 7x7网格中省份的位置索引
        self.province_positions = {
            1: (5, 2),   # Beijing
            2: (5, 3),   # Tianjin  
            3: (4, 2),   # Hebei
            4: (3, 2),   # Shanxi
            5: (4, 1),   # Inner Mongolia
            6: (6, 2),   # Liaoning
            7: (7, 2),   # Jilin
            8: (7, 1),   # Heilongjiang
            9: (7, 4),   # Shanghai
            10: (6, 4),  # Jiangsu
            11: (6, 5),  # Zhejiang
            12: (5, 4),  # Anhui
            13: (6, 6),  # Fujian
            14: (5, 5),  # Jiangxi
            15: (6, 3),  # Shandong
            16: (4, 3),  # Henan
            17: (4, 4),  # Hubei
            18: (4, 5),  # Hunan
            19: (5, 6),  # Guangdong
            20: (4, 6),  # Guangxi
            21: (5, 7),  # Hainan
            22: (3, 4),  # Chongqing
            23: (2, 5),  # Sichuan
            24: (3, 5),  # Guizhou
            25: (3, 6),  # Yunnan
            26: (1, 4),  # Tibet
            27: (3, 3),  # Shaanxi
            28: (2, 2),  # Gansu
            29: (2, 4),  # Qinghai
            30: (2, 3),  # Ningxia
            31: (1, 3)   # Xinjiang
        }
        
        # 英文省份名称列表
        self.province_names_en = [
            'Beijing', 'Tianjin', 'Hebei', 'Shanxi', 'Inner Mongolia', 'Liaoning', 'Jilin', 'Heilongjiang',
            'Shanghai', 'Jiangsu', 'Zhejiang', 'Anhui', 'Fujian', 'Jiangxi', 'Shandong', 'Henan',
            'Hubei', 'Hunan', 'Guangdong', 'Guangxi', 'Hainan', 'Chongqing', 'Sichuan', 'Guizhou',
            'Yunnan', 'Tibet', 'Shaanxi', 'Gansu', 'Qinghai', 'Ningxia', 'Xinjiang'
        ]
    
    def _to_numpy(self, matrix: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """Convert tensor to numpy array"""
        if isinstance(matrix, torch.Tensor):
            return matrix.detach().cpu().numpy()
        return np.asarray(matrix)
    
    def find_province_position(self, province_idx: int) -> tuple:
        """找到省份在7x7网格中的位置"""
        if province_idx in self.province_positions:
            col, row = self.province_positions[province_idx]
            # 与参考实现一致：返回0-based的(row, col)
            return (row - 1, col - 1)
        return None
    
    def create_od_matrix(self, matrix_31x31: np.ndarray, origin_idx: int) -> np.ndarray:
        """创建单个省份的OD矩阵（7x7）"""
        matrix = np.zeros((7, 7))
        
        origin_province_idx = origin_idx + 1
        if origin_province_idx in self.province_positions:
            # 遍历所有destination省份
            for dest_idx in range(31):
                if dest_idx != origin_idx:  # 排除自身
                    dest_province_idx = dest_idx + 1
                    dest_pos = self.find_province_position(dest_province_idx)
                    if dest_pos:
                        # 原始矩阵: 横轴=迁出地(列=origin), 纵轴=目的地(行=dest)
                        # 因此值应取 matrix[dest, origin]
                        matrix[dest_pos[0], dest_pos[1]] = matrix_31x31[dest_idx, origin_idx]
        
        return matrix
    
    def create_do_matrix(self, matrix_31x31: np.ndarray, dest_idx: int) -> np.ndarray:
        """创建单个省份的DO矩阵（7x7）"""
        matrix = np.zeros((7, 7))
        
        dest_province_idx = dest_idx + 1
        if dest_province_idx in self.province_positions:
            # 遍历所有origin省份
            for origin_idx in range(31):
                if origin_idx != dest_idx:  # 排除自身
                    origin_province_idx = origin_idx + 1
                    origin_pos = self.find_province_position(origin_province_idx)
                    if origin_pos:
                        # 原始矩阵行=dest, 列=origin
                        matrix[origin_pos[0], origin_pos[1]] = matrix_31x31[dest_idx, origin_idx]
        
        return matrix
    
    def create_complete_od_matrix(self, matrix_31x31: np.ndarray) -> np.ndarray:
        """创建完整的49x49 OD矩阵"""
        big_matrix = np.zeros((49, 49))
        
        for origin_idx in range(31):
            origin_province_idx = origin_idx + 1
            od_matrix = self.create_od_matrix(matrix_31x31, origin_idx)
            origin_pos = self.find_province_position(origin_province_idx)
            
            if origin_pos:
                row_start = origin_pos[0] * 7
                row_end = row_start + 7
                col_start = origin_pos[1] * 7
                col_end = col_start + 7
                big_matrix[row_start:row_end, col_start:col_end] = od_matrix
        
        return big_matrix
    
    def create_complete_do_matrix(self, matrix_31x31: np.ndarray) -> np.ndarray:
        """创建完整的49x49 DO矩阵"""
        big_matrix = np.zeros((49, 49))
        
        for dest_idx in range(31):
            dest_province_idx = dest_idx + 1
            do_matrix = self.create_do_matrix(matrix_31x31, dest_idx)
            dest_pos = self.find_province_position(dest_province_idx)
            
            if dest_pos:
                row_start = dest_pos[0] * 7
                row_end = row_start + 7
                col_start = dest_pos[1] * 7
                col_end = col_start + 7
                big_matrix[row_start:row_end, col_start:col_end] = do_matrix
        
        return big_matrix
    
    def plot_matrix(self, matrix: np.ndarray, save_path: str, vmin: float, vmax: float, cmap: str, dpi: int = 300):
        """绘制49x49矩阵图"""
        fig, ax = plt.subplots(figsize=(20, 20))
        
        # 设置背景为纯白
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        
        # 创建掩码，将0值（无数据）设置为透明
        masked_matrix = np.ma.masked_where(matrix == 0, matrix)
        
        # 绘制矩阵，使用流畅的颜色映射，调整范围以匹配新的标签
        im = ax.imshow(masked_matrix, cmap=cmap, vmin=vmin, vmax=vmax)
        
        # 获取所有有省份的7x7子网格位置
        province_positions = set()
        for i, province_name in enumerate(self.province_names_en):
            province_idx = i + 1
            pos = self.find_province_position(province_idx)
            if pos:
                # pos 为 (row0, col0) 的0基坐标
                province_positions.add((pos[0], pos[1]))
        
        # 添加大格网边框线（7x7子网格）- 只绘制有省份的格网
        for row, col in province_positions:
            # 绘制该省份7x7子网格的边框
            row_start = row * 7
            row_end = (row + 1) * 7
            col_start = col * 7
            col_end = (col + 1) * 7
            
            # 绘制边框线
            thick = 1.5
            ax.axvline(col_start - 0.5, color='black', linewidth=thick)
            ax.axvline(col_end - 0.5, color='black', linewidth=thick)
            ax.axhline(row_start - 0.5, color='black', linewidth=thick)
            ax.axhline(row_end - 0.5, color='black', linewidth=thick)
            
            # 添加小格网边框线 - 只对有省份的子网格内部添加，更细的线条
            for i in range(row_start + 1, row_end):  # 避免重复绘制边界
                ax.axhline(i - 0.5, color='gray', linewidth=0.3, alpha=0.5)
            for j in range(col_start + 1, col_end):  # 避免重复绘制边界
                ax.axvline(j - 0.5, color='gray', linewidth=0.3, alpha=0.5)
        
        # 隐藏坐标轴和标尺
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xticklabels([])
        ax.set_yticklabels([])

        # 统一绘制最外围的大框线，线宽与大格网一致
        if province_positions:
            min_row = min(r for r, _ in province_positions)
            max_row = max(r for r, _ in province_positions)
            min_col = min(c for _, c in province_positions)
            max_col = max(c for _, c in province_positions)

            outer_thick = 3.0
            left = min_col * 7 - 0.5
            right = (max_col + 1) * 7 - 0.5
            top = min_row * 7 - 0.5
            bottom = (max_row + 1) * 7 - 0.5

            ax.axvline(left, color='black', linewidth=outer_thick)
            ax.axvline(right, color='black', linewidth=outer_thick)
            ax.axhline(top, color='black', linewidth=outer_thick)
            ax.axhline(bottom, color='black', linewidth=outer_thick)
        
        # 隐藏坐标轴边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        
        # 添加英文省份名称标签 - 向左移动半个小格网，字体稍微大一点
        for i, province_name in enumerate(self.province_names_en):
            province_idx = i + 1
            pos = self.find_province_position(province_idx)
            if pos:
                # 计算左下角位置，向左移动更多一点
                label_x = pos[1] * 7 + 0.5 - 0.8
                label_y = pos[0] * 7 + 6.5
                ax.text(label_x, label_y, province_name,
                       ha='left', va='bottom', fontsize=14, fontweight='bold',
                       color='black')
        
        # 不设置标题（去掉标题）
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.ax.tick_params(labelsize=16)
        
        # 保存图片
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        
        print(f"已保存: {save_path}")
    
    def save_od_do_heatmaps(self, matrix: Union[np.ndarray, torch.Tensor], 
                           basename: str, *, is_weight: bool = False,
                           vmin: Optional[float] = None, vmax: Optional[float] = None,
                           cmap: str = 'Reds', dpi: int = 300) -> Tuple[str, str]:
        """
        保存OD和DO热力图
        
        Args:
            matrix: 31x31矩阵
            basename: 文件名基础名
            is_weight: 是否为权重矩阵（决定色标范围）
            vmin, vmax: 自定义色标范围
            cmap: 颜色映射
            dpi: 图片分辨率
            
        Returns:
            (od_path, do_path): OD和DO图片路径
        """
        mat = self._to_numpy(matrix)
        
        # 检查矩阵维度
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(f"Matrix must be square 2D array, got shape {mat.shape}")
        
        if mat.shape[0] != 31:
            raise ValueError(f"Matrix must be 31x31 for 31 provinces, got {mat.shape[0]}x{mat.shape[1]}")
        
        # 计算色标范围
        if is_weight:
            vmin_eff, vmax_eff = 0.0, 1.0
        else:
            data_min = float(np.nanmin(mat))
            data_max = float(np.nanmax(mat))
            vmin_eff = data_min if vmin is None else vmin
            vmax_eff = data_max if vmax is None else vmax
        
        # 生成文件路径
        od_path = os.path.join(self.output_dir, f"{basename}_OD.png")
        do_path = os.path.join(self.output_dir, f"{basename}_DO.png")
        
        # 创建完整的49x49矩阵
        od_matrix_49x49 = self.create_complete_od_matrix(mat)
        do_matrix_49x49 = self.create_complete_do_matrix(mat)
        
        # 绘制OD矩阵：大格=迁出地，小格=目的地 → 使用OD大矩阵
        self.plot_matrix(od_matrix_49x49, od_path, vmin_eff, vmax_eff, cmap, dpi)
        
        # 绘制DO矩阵：大格=目的地，小格=迁出地 → 使用DO大矩阵
        self.plot_matrix(do_matrix_49x49, do_path, vmin_eff, vmax_eff, cmap, dpi)
        
        return od_path, do_path


# 便捷函数
def save_od_do_heatmaps(matrix: Union[np.ndarray, torch.Tensor], 
                       region_names_en: Optional[list], 
                       out_dir: str, basename: str, *, 
                       is_weight: bool = False, vmin: Optional[float] = None, 
                       vmax: Optional[float] = None, cmap: str = 'Reds', 
                       dpi: int = 300, fontsize: int = 7, 
                       show_grid: bool = False) -> Tuple[str, str]:
    """
    便捷函数：保存OD和DO热力图
    
    Args:
        matrix: 31x31矩阵
        region_names_en: 英文省份名称列表（未使用，保持兼容性）
        out_dir: 输出目录
        basename: 文件名基础名
        is_weight: 是否为权重矩阵
        vmin, vmax: 自定义色标范围
        cmap: 颜色映射
        dpi: 图片分辨率
        fontsize: 字体大小（未使用，保持兼容性）
        show_grid: 是否显示网格（未使用，保持兼容性）
        
    Returns:
        (od_path, do_path): OD和DO图片路径
    """
    plotter = ODDOPlotter(out_dir)
    return plotter.save_od_do_heatmaps(matrix, basename, is_weight=is_weight, 
                                      vmin=vmin, vmax=vmax, cmap=cmap, dpi=dpi)