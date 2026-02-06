#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
辅助数据处理器 - 处理迁移流之外的数据
用于准备GDP、人口、位置等数据，为Generalized SIM建模做准备

主要功能：
1. 处理GDP和人口数据，通过Kronecker积计算各年份各流对应的n*n向量
2. 按时间维度扩充为T*n*n向量（数据滞后一年）
3. 基于经纬度计算省份间距离矩阵
4. 计算8-最近邻W矩阵（行归一化）和8-最近邻mask矩阵
5. 通过Kronecker积计算对应的W_o和W_d矩阵
"""

import os
import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import warnings
from math import radians, cos, sin, asin, sqrt


def exclude_intra_flows(W: torch.Tensor, n: int, normalize: bool = True) -> torch.Tensor:
    """
    去除空间权重矩阵中的内部流对应的行列
    
    基于MATLAB代码excw函数的Python实现：
    删除代表区域内部流的行和列，只保留区域间流
    
    Args:
        W: 空间权重矩阵 (n²×n²)
        n: 区域数量
        normalize: 是否对结果进行行归一化
        
    Returns:
        W2: 去除内部流后的权重矩阵 ((n²-n)×(n²-n))
    """
    N = n * n
    device = W.device
    
    # 创建索引，排除对角块（内部流）
    # 对于n×n的O-D矩阵，内部流位于位置: [0,0], [n+1, n+1], [2*(n+1), 2*(n+1)], ...
    inter_flow_indices = []
    
    for i in range(N):
        # 计算当前索引对应的origin和destination
        origin = i // n
        destination = i % n
        # 如果不是内部流（origin != destination），则保留
        if origin != destination:
            inter_flow_indices.append(i)
    
    inter_flow_indices = torch.tensor(inter_flow_indices, device=device)
    
    # 提取对应的行和列
    W2 = W[inter_flow_indices][:, inter_flow_indices]
    
    # 行归一化
    if normalize:
        row_sums = W2.sum(dim=1, keepdim=True)
        row_sums[row_sums == 0] = 1.0  # 避免除零
        W2 = W2 / row_sums
    
    return W2


class AuxiliaryDataProcessor:
    """辅助数据处理器"""
    
    def __init__(self, data_dir: str = "../data", device: str = "cpu", exclude_intra_flows: bool = False):
        """
        初始化处理器
        
        Args:
            data_dir: 数据文件夹路径
            device: 计算设备 ("cpu", "cuda", "mps")
            exclude_intra_flows: 是否排除内部流（省内流动）
        """
        self.data_dir = data_dir
        self.device = torch.device(device)
        self.exclude_intra_flows = exclude_intra_flows
        
        # 数据存储
        self.gdp_data = None
        self.pop_data = None
        self.location_data = None
        self.province_names = None
        self.n_provinces = None
        
        # 处理结果存储
        self.distance_matrix = None
        self.W_matrix = None  # 8-最近邻，行归一化
        self.mask_matrix = None  # 8-最近邻，不归一化
        self.W_o = None  # Origin spatial weight matrix
        self.W_d = None  # Destination spatial weight matrix
        self.W_o_inter = None  # 排除内部流的W_o
        self.W_d_inter = None  # 排除内部流的W_d
        
    def load_data(self) -> None:
        """加载所有原始数据"""
        print("正在加载原始数据...")
        
        # 加载GDP数据
        gdp_path = os.path.join(self.data_dir, "gdp.csv")
        if os.path.exists(gdp_path):
            # 尝试不同的编码格式，跳过前3行元数据
            for encoding in ['gbk', 'gb2312', 'utf-8']:
                try:
                    self.gdp_data = pd.read_csv(gdp_path, encoding=encoding, skiprows=3)
                    print(f"✓ GDP数据加载完成: {self.gdp_data.shape} (编码: {encoding})")
                    break
                except (UnicodeDecodeError, pd.errors.ParserError):
                    continue
            else:
                raise UnicodeDecodeError("无法解码GDP数据文件")
        else:
            raise FileNotFoundError(f"GDP数据文件不存在: {gdp_path}")
        
        # 加载人口数据
        pop_path = os.path.join(self.data_dir, "pop.csv")
        if os.path.exists(pop_path):
            # 尝试不同的编码格式，跳过前3行元数据
            for encoding in ['gbk', 'gb2312', 'utf-8']:
                try:
                    self.pop_data = pd.read_csv(pop_path, encoding=encoding, skiprows=3)
                    print(f"✓ 人口数据加载完成: {self.pop_data.shape} (编码: {encoding})")
                    break
                except (UnicodeDecodeError, pd.errors.ParserError):
                    continue
            else:
                raise UnicodeDecodeError("无法解码人口数据文件")
        else:
            raise FileNotFoundError(f"人口数据文件不存在: {pop_path}")
            
        # 加载位置数据
        location_path = os.path.join(self.data_dir, "location.csv")
        if os.path.exists(location_path):
            # 尝试不同的编码格式
            for encoding in ['utf-8', 'gbk', 'gb2312']:
                try:
                    self.location_data = pd.read_csv(location_path, encoding=encoding)
                    print(f"✓ 位置数据加载完成: {self.location_data.shape} (编码: {encoding})")
                    break
                except (UnicodeDecodeError, pd.errors.ParserError):
                    continue
            else:
                raise UnicodeDecodeError("无法解码位置数据文件")
        else:
            raise FileNotFoundError(f"位置数据文件不存在: {location_path}")
        
        # 标准化省份名称
        self.location_data = self._standardize_province_names(self.location_data)
        
        # 提取省份名称和数量
        self.province_names = self.location_data.iloc[:, 0].tolist()
        self.n_provinces = len(self.province_names)
        print(f"✓ 省份数量: {self.n_provinces}")
        print(f"  省份列表: {self.province_names[:5]}...")  # 显示前5个省份
        
    def _clean_data_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """清理数据列名，移除年份后的中文字符"""
        cleaned_df = df.copy()
        
        # 清理列名，只保留年份数字
        new_columns = []
        for col in cleaned_df.columns:
            if col == cleaned_df.columns[0]:  # 第一列是省份名
                new_columns.append(col)
            else:
                # 提取年份数字
                year_str = ''.join(filter(str.isdigit, str(col)))
                if year_str:
                    new_columns.append(int(year_str))
                else:
                    new_columns.append(col)
        
        cleaned_df.columns = new_columns
        return cleaned_df
    
    def _standardize_province_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """标准化省份名称"""
        cleaned_df = df.copy()
        
        # 移除省份名称中的后缀和空格
        def clean_province_name(name):
            name = str(name).strip()
            # 移除省市自治区等后缀
            suffixes = ['省', '市', '自治区', '壮族自治区', '回族自治区', '维吾尔自治区']
            for suffix in suffixes:
                if name.endswith(suffix):
                    name = name[:-len(suffix)]
                    break
            # 移除多余空格并标准化格式
            name = name.replace(' ', '').replace('　', '')
            # 特殊处理
            if '内蒙古' in name:
                name = '内蒙古'
            elif '黑龙江' in name:
                name = '黑龙江'
            elif '广西' in name:
                name = '广西'
            elif '宁夏' in name:
                name = '宁夏'
            elif '新疆' in name:
                name = '新疆'
            
            return name
        
        cleaned_df.iloc[:, 0] = cleaned_df.iloc[:, 0].apply(clean_province_name)
        return cleaned_df
    
    def _filter_valid_provinces(self, df: pd.DataFrame) -> pd.DataFrame:
        """过滤出有效的省份数据，移除注释行"""
        # 基于第一列是否为有效省份名称进行过滤
        valid_provinces = [
            '北京', '天津', '河北', '山西', '内蒙古', '辽宁', '吉林', '黑龙江',
            '上海', '江苏', '浙江', '安徽', '福建', '江西', '山东', '河南',
            '湖北', '湖南', '广东', '广西', '海南', '重庆', '四川', '贵州',
            '云南', '西藏', '陕西', '甘肃', '青海', '宁夏', '新疆'
        ]
        
        # 标准化省份名称
        df = self._standardize_province_names(df)
        
        # 过滤有效省份
        mask = df.iloc[:, 0].isin(valid_provinces)
        filtered_df = df[mask].copy()
        
        return filtered_df
        
    def calculate_distance_matrix(self) -> torch.Tensor:
        """
        基于经纬度计算省份间距离矩阵（球面距离）
        
        Returns:
            distance_matrix: (n_provinces, n_provinces) 距离矩阵，单位：公里
        """
        print("正在计算距离矩阵...")
        
        def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
            """
            计算两点间的球面距离（Haversine公式）
            
            Args:
                lat1, lon1: 第一个点的纬度和经度
                lat2, lon2: 第二个点的纬度和经度
                
            Returns:
                距离（公里）
            """
            # 转换为弧度
            lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
            
            # Haversine公式
            dlat = lat2 - lat1
            dlon = lon2 - lon1
            a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
            c = 2 * asin(sqrt(a))
            
            # 地球半径（公里）
            r = 6371
            return c * r
        
        # 提取经纬度
        lons = self.location_data.iloc[:, 1].values  # 经度
        lats = self.location_data.iloc[:, 2].values  # 纬度
        
        # 计算距离矩阵
        distance_matrix = np.zeros((self.n_provinces, self.n_provinces))
        
        for i in range(self.n_provinces):
            for j in range(self.n_provinces):
                if i != j:
                    distance_matrix[i, j] = haversine_distance(
                        lats[i], lons[i], lats[j], lons[j]
                    )
                # 对角线元素保持为0（自己到自己的距离）
        
        self.distance_matrix = torch.tensor(distance_matrix, dtype=torch.float32, device=self.device)
        print(f"✓ 距离矩阵计算完成: {self.distance_matrix.shape}")
        print(f"  平均距离: {self.distance_matrix[self.distance_matrix > 0].mean():.2f} 公里")
        
        return self.distance_matrix
    
    def calculate_weight_matrices(self, k_neighbors: int = 8, k_mask: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        基于k-最近邻计算权重矩阵和mask矩阵
        
        Args:
            k_neighbors: W矩阵的最近邻数量（默认8）
            k_mask: mask矩阵的最近邻数量（默认8）
            
        Returns:
            W_matrix: (n_provinces, n_provinces) W矩阵，行归一化
            mask_matrix: (n_provinces, n_provinces) mask矩阵，不归一化
        """
        print(f"正在计算权重矩阵（{k_neighbors}-最近邻）和mask矩阵（{k_mask}-最近邻）...")
        
        if self.distance_matrix is None:
            raise ValueError("请先计算距离矩阵")
        
        def create_knn_matrix(distance_matrix: torch.Tensor, k: int, normalize: bool = True) -> torch.Tensor:
            """创建k-最近邻矩阵"""
            n = distance_matrix.shape[0]
            knn_matrix = torch.zeros_like(distance_matrix)
            
            for i in range(n):
                # 获取第i行的距离，排除自己
                distances = distance_matrix[i].clone()
                distances[i] = float('inf')  # 排除自己
                
                # 找到k个最近邻
                _, indices = torch.topk(distances, k, largest=False)
                knn_matrix[i, indices] = 1.0
            
            # 行归一化
            if normalize:
                row_sums = knn_matrix.sum(dim=1, keepdim=True)
                row_sums[row_sums == 0] = 1.0  # 避免除零
                knn_matrix = knn_matrix / row_sums
            
            return knn_matrix
        
        # 计算W矩阵（8-最近邻，行归一化）
        self.W_matrix = create_knn_matrix(self.distance_matrix, k_neighbors, normalize=True)
        print(f"✓ W矩阵计算完成: {self.W_matrix.shape}")
        print(f"  每行和: {self.W_matrix.sum(dim=1).unique()}")
        
        # 计算mask矩阵（8-最近邻，不归一化）
        self.mask_matrix = create_knn_matrix(self.distance_matrix, k_mask, normalize=False)
        print(f"✓ mask矩阵计算完成: {self.mask_matrix.shape}")
        print(f"  非零元素数: {(self.mask_matrix > 0).sum().item()}")
        
        return self.W_matrix, self.mask_matrix
    
    def calculate_kronecker_weight_matrices(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        通过Kronecker积计算W_o和W_d矩阵
        
        Returns:
            W_o: Origin spatial weight matrix (n²×n²)
            W_d: Destination spatial weight matrix (n²×n²)
        """
        print("正在计算Kronecker积权重矩阵...")
        
        if self.W_matrix is None:
            raise ValueError("请先计算W矩阵")
        
        n = self.n_provinces
        I = torch.eye(n, dtype=torch.float32, device=self.device)
        
        # W_o = W ⊗ I （对origin进行空间加权）
        self.W_o = torch.kron(self.W_matrix, I)
        
        # W_d = I ⊗ W （对destination进行空间加权）
        self.W_d = torch.kron(I, self.W_matrix)
        
        print(f"✓ W_o矩阵计算完成: {self.W_o.shape}")
        print(f"✓ W_d矩阵计算完成: {self.W_d.shape}")
        
        # 如果需要排除内部流，计算相应的矩阵
        if self.exclude_intra_flows:
            print("正在计算排除内部流的权重矩阵...")
            self.W_o_inter = exclude_intra_flows(self.W_o, n, normalize=True)
            self.W_d_inter = exclude_intra_flows(self.W_d, n, normalize=True)
            print(f"✓ W_o_inter矩阵计算完成: {self.W_o_inter.shape}")
            print(f"✓ W_d_inter矩阵计算完成: {self.W_d_inter.shape}")
        
        return self.W_o, self.W_d
    
    def process_economic_data(self, years: List[int] = [2022, 2023, 2024]) -> Dict[str, torch.Tensor]:
        """
        处理GDP和人口数据，计算各年份各流对应的特征向量
        
        Args:
            years: 要处理的年份列表
            
        Returns:
            包含处理后数据的字典
        """
        print(f"正在处理经济数据（年份: {years}）...")
        
        # 清理数据列名
        gdp_clean = self._clean_data_columns(self.gdp_data)
        pop_clean = self._clean_data_columns(self.pop_data)
        
        # 过滤有效省份数据
        gdp_filtered = self._filter_valid_provinces(gdp_clean)
        pop_filtered = self._filter_valid_provinces(pop_clean)
        
        # 标准化位置数据的省份名称
        location_clean = self._standardize_province_names(self.location_data)
        
        # 重新提取标准化后的省份名称列表
        standard_province_names = location_clean.iloc[:, 0].tolist()
        
        # 确保省份顺序一致，设置索引
        gdp_clean = gdp_filtered.set_index(gdp_filtered.columns[0])
        pop_clean = pop_filtered.set_index(pop_filtered.columns[0])
        
        # 按照标准化的省份顺序重新排列
        gdp_ordered = gdp_clean.reindex(standard_province_names)
        pop_ordered = pop_clean.reindex(standard_province_names)
        
        # 检查是否有缺失的省份
        if gdp_ordered.isna().any().any() or pop_ordered.isna().any().any():
            missing_gdp = gdp_ordered.isna().any(axis=1).sum()
            missing_pop = pop_ordered.isna().any(axis=1).sum()
            print(f"警告: GDP数据缺失省份数: {missing_gdp}, 人口数据缺失省份数: {missing_pop}")
            # 填充缺失值为0或删除缺失行
            gdp_ordered = gdp_ordered.fillna(0)
            pop_ordered = pop_ordered.fillna(0)
        
        result = {}
        
        for year in years:
            if year not in gdp_ordered.columns or year not in pop_ordered.columns:
                warnings.warn(f"年份 {year} 的数据不完整，跳过")
                continue
            
            # 提取该年份的数据
            gdp_year = gdp_ordered[year].values
            pop_year = pop_ordered[year].values
            
            # 转换为torch tensor
            gdp_tensor = torch.tensor(gdp_year, dtype=torch.float32, device=self.device)
            pop_tensor = torch.tensor(pop_year, dtype=torch.float32, device=self.device)
            
            # 计算人均GDP
            pcgdp_tensor = gdp_tensor / pop_tensor
            
            # 通过Kronecker积计算各流对应的特征
            # Origin特征：每个origin的特征扩展到所有destination
            gdp_o = torch.kron(gdp_tensor, torch.ones(self.n_provinces, device=self.device))
            pop_o = torch.kron(pop_tensor, torch.ones(self.n_provinces, device=self.device))
            pcgdp_o = torch.kron(pcgdp_tensor, torch.ones(self.n_provinces, device=self.device))
            
            # Destination特征：每个destination的特征扩展到所有origin
            gdp_d = torch.kron(torch.ones(self.n_provinces, device=self.device), gdp_tensor)
            pop_d = torch.kron(torch.ones(self.n_provinces, device=self.device), pop_tensor)
            pcgdp_d = torch.kron(torch.ones(self.n_provinces, device=self.device), pcgdp_tensor)
            
            # 重塑为n×n矩阵格式
            n = self.n_provinces
            year_data = {
                'gdp_o': gdp_o.view(n, n),
                'pop_o': pop_o.view(n, n),
                'pcgdp_o': pcgdp_o.view(n, n),
                'gdp_d': gdp_d.view(n, n),
                'pop_d': pop_d.view(n, n),
                'pcgdp_d': pcgdp_d.view(n, n),
                # 原始向量形式（用于模型输入）
                'gdp_o_vec': gdp_o,
                'pop_o_vec': pop_o,
                'pcgdp_o_vec': pcgdp_o,
                'gdp_d_vec': gdp_d,
                'pop_d_vec': pop_d,
                'pcgdp_d_vec': pcgdp_d
            }
            
            # 如果需要排除内部流，添加相应的向量
            if self.exclude_intra_flows:
                # 创建排除内部流的索引
                inter_flow_indices = []
                for i in range(n * n):
                    origin = i // n
                    destination = i % n
                    if origin != destination:
                        inter_flow_indices.append(i)
                
                inter_flow_indices = torch.tensor(inter_flow_indices, device=self.device)
                
                # 提取区域间流的数据
                year_data.update({
                    'gdp_o_vec_inter': gdp_o[inter_flow_indices],
                    'pop_o_vec_inter': pop_o[inter_flow_indices],
                    'pcgdp_o_vec_inter': pcgdp_o[inter_flow_indices],
                    'gdp_d_vec_inter': gdp_d[inter_flow_indices],
                    'pop_d_vec_inter': pop_d[inter_flow_indices],
                    'pcgdp_d_vec_inter': pcgdp_d[inter_flow_indices]
                })
            
            result[year] = year_data
        
        print(f"✓ 经济数据处理完成，共处理 {len(result)} 个年份")
        return result
    
    def create_time_extended_data(self, economic_data: Dict[str, torch.Tensor], 
                                flow_years: List[int] = [2023, 2024]) -> Dict[str, torch.Tensor]:
        """
        按时间扩充数据为T×n×n格式
        数据滞后一年：2022年的数据对应2023年的流，2023年的数据对应2024年的流
        
        Args:
            economic_data: 经济数据字典
            flow_years: 流数据对应的年份
            
        Returns:
            时间扩充后的数据字典
        """
        print(f"正在创建时间扩充数据（流年份: {flow_years}）...")
        
        data_years = [year - 1 for year in flow_years]  # 数据滞后一年
        T = len(flow_years)
        n = self.n_provinces
        
        # 变量名列表
        var_names = ['gdp_o', 'pop_o', 'pcgdp_o', 'gdp_d', 'pop_d', 'pcgdp_d']
        vec_var_names = ['gdp_o_vec', 'pop_o_vec', 'pcgdp_o_vec', 'gdp_d_vec', 'pop_d_vec', 'pcgdp_d_vec']
        
        # 如果排除内部流，添加相应的变量名
        if self.exclude_intra_flows:
            vec_var_names_inter = ['gdp_o_vec_inter', 'pop_o_vec_inter', 'pcgdp_o_vec_inter', 
                                 'gdp_d_vec_inter', 'pop_d_vec_inter', 'pcgdp_d_vec_inter']
        
        result = {}
        
        # 创建T×n×n格式的数据
        for var_name in var_names:
            var_data = torch.zeros(T, n, n, dtype=torch.float32, device=self.device)
            for t, data_year in enumerate(data_years):
                if data_year in economic_data:
                    var_data[t] = economic_data[data_year][var_name]
                else:
                    warnings.warn(f"年份 {data_year} 的数据不存在，使用零填充")
            result[var_name] = var_data
        
        # 创建T×n²格式的向量数据（用于模型输入）
        for var_name in vec_var_names:
            var_data = torch.zeros(T, n * n, dtype=torch.float32, device=self.device)
            for t, data_year in enumerate(data_years):
                if data_year in economic_data:
                    var_data[t] = economic_data[data_year][var_name]
                else:
                    warnings.warn(f"年份 {data_year} 的数据不存在，使用零填充")
            result[var_name] = var_data
        
        # 如果排除内部流，创建T×(n²-n)格式的向量数据
        if self.exclude_intra_flows:
            n_inter = n * (n - 1)  # 排除内部流后的流数量
            for var_name in vec_var_names_inter:
                var_data = torch.zeros(T, n_inter, dtype=torch.float32, device=self.device)
                for t, data_year in enumerate(data_years):
                    if data_year in economic_data:
                        var_data[t] = economic_data[data_year][var_name]
                    else:
                        warnings.warn(f"年份 {data_year} 的数据不存在，使用零填充")
                result[var_name] = var_data
        
        # 添加时间信息
        result['flow_years'] = flow_years
        result['data_years'] = data_years
        result['T'] = T
        result['n'] = n
        
        print(f"✓ 时间扩充数据创建完成: T={T}, n={n}")
        return result
    
    def process_all_data(self, flow_years: List[int] = [2023, 2024]) -> Dict[str, torch.Tensor]:
        """
        完整的数据处理流程
        
        Args:
            flow_years: 流数据对应的年份
            
        Returns:
            包含所有处理后数据的字典
        """
        print("开始完整数据处理流程...")
        
        # 1. 加载原始数据
        self.load_data()
        
        # 2. 计算距离矩阵
        self.calculate_distance_matrix()
        
        # 3. 计算权重矩阵和mask矩阵
        self.calculate_weight_matrices()
        
        # 4. 计算Kronecker积权重矩阵
        self.calculate_kronecker_weight_matrices()
        
        # 5. 处理经济数据
        data_years = [year - 1 for year in flow_years]  # 数据滞后一年
        economic_data = self.process_economic_data(data_years)
        
        # 6. 创建时间扩充数据
        time_extended_data = self.create_time_extended_data(economic_data, flow_years)
        
        # 7. 整合所有结果
        result = {
            # 基础信息
            'n_provinces': self.n_provinces,
            'province_names': self.province_names,
            'device': str(self.device),
            'exclude_intra_flows': self.exclude_intra_flows,
            
            # 空间数据
            'distance_matrix': self.distance_matrix,
            'W_matrix': self.W_matrix,
            'mask_matrix': self.mask_matrix,
            'W_o': self.W_o,
            'W_d': self.W_d,
            
            # 时间扩充的经济数据
            **time_extended_data
        }
        
        # 如果计算了排除内部流的矩阵，添加到结果中
        if self.exclude_intra_flows and self.W_o_inter is not None:
            result.update({
                'W_o_inter': self.W_o_inter,
                'W_d_inter': self.W_d_inter,
                'n_inter_flows': self.n_provinces * (self.n_provinces - 1)
            })
        
        print("✓ 完整数据处理流程完成")
        print(f"  省份数量: {self.n_provinces}")
        print(f"  时间期数: {time_extended_data['T']}")
        print(f"  设备: {self.device}")
        
        return result
    
    def save_processed_data(self, data: Dict[str, torch.Tensor], 
                          save_path: str = "./processed_auxiliary_data.pt") -> None:
        """
        保存处理后的数据
        
        Args:
            data: 处理后的数据字典
            save_path: 保存路径
        """
        print(f"正在保存处理后的数据到 {save_path}...")
        
        # 将所有tensor移到CPU以便保存
        cpu_data = {}
        for key, value in data.items():
            if torch.is_tensor(value):
                cpu_data[key] = value.cpu()
            else:
                cpu_data[key] = value
        
        torch.save(cpu_data, save_path)
        print(f"✓ 数据保存完成")
    
    @staticmethod
    def load_processed_data(load_path: str, device: str = "cpu") -> Dict[str, torch.Tensor]:
        """
        加载处理后的数据
        
        Args:
            load_path: 数据文件路径
            device: 目标设备
            
        Returns:
            处理后的数据字典
        """
        print(f"正在从 {load_path} 加载处理后的数据...")
        
        data = torch.load(load_path, map_location=device)
        
        print(f"✓ 数据加载完成")
        print(f"  省份数量: {data.get('n_provinces', 'N/A')}")
        print(f"  时间期数: {data.get('T', 'N/A')}")
        
        return data


def main():
    """示例用法"""
    print("=== 示例1: 包含内部流的数据处理 ===")
    # 创建处理器（包含内部流）
    processor1 = AuxiliaryDataProcessor(
        data_dir="../data",
        device="cpu",  # 可改为 "cuda" 或 "mps"
        exclude_intra_flows=False
    )
    
    # 处理所有数据
    processed_data1 = processor1.process_all_data(flow_years=[2023, 2024, 2025])
    
    # 保存数据
    processor1.save_processed_data(processed_data1, "./processed_auxiliary_data_with_intra.pt")
    
    print("\n=== 示例2: 排除内部流的数据处理 ===")
    # 创建处理器（排除内部流）
    processor2 = AuxiliaryDataProcessor(
        data_dir="../data",
        device="cpu",  # 可改为 "cuda" 或 "mps"
        exclude_intra_flows=True
    )
    
    # 处理所有数据
    processed_data2 = processor2.process_all_data(flow_years=[2023, 2024, 2025])
    
    # 保存数据
    processor2.save_processed_data(processed_data2, "./processed_auxiliary_data_inter_only.pt")
    
    # 显示对比统计信息
    print("\n=== 数据统计对比 ===")
    print("包含内部流:")
    print(f"  省份数量: {processed_data1['n_provinces']}")
    print(f"  W_o矩阵形状: {processed_data1['W_o'].shape}")
    print(f"  GDP_o向量形状: {processed_data1['gdp_o_vec'].shape}")
    
    print("排除内部流:")
    print(f"  省份数量: {processed_data2['n_provinces']}")
    print(f"  W_o_inter矩阵形状: {processed_data2['W_o_inter'].shape}")
    print(f"  GDP_o_inter向量形状: {processed_data2['gdp_o_vec_inter'].shape}")
    print(f"  区域间流数量: {processed_data2['n_inter_flows']}")
    
    # 显示维度变化
    n = processed_data1['n_provinces']
    print(f"\n维度变化: {n}×{n}={n*n} → {n}×{n-1}={n*(n-1)} (减少{n}个内部流)")


if __name__ == "__main__":
    main()
