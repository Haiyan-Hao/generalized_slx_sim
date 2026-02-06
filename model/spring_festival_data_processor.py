"""
Spring Festival Migration Data Processor for Generalized SIM-SLX Model

This module processes spring festival migration data from CSV files in daily_matrices folders
and converts them into the required tensor format (1*T*n*n) for the Generalized SIM-SLX model.
"""

import os
import pandas as pd
import torch
import numpy as np
from datetime import datetime, timedelta
import glob
from typing import List, Tuple, Dict, Optional
import warnings


class SpringFestivalDataProcessor:
    """
    处理春节迁移数据的主要类
    
    这个类负责：
    1. 读取spring_festival_xxxx_data文件夹中的CSV文件
    2. 按时间排序数据
    3. 转换为Generalized_SIM_SLX模型所需的1*T*n*n torch张量格式
    """
    
    def __init__(self, base_data_path: str, device: str = 'cpu', exclude_intra_flows: bool = False):
        """
        初始化数据处理器
        
        Args:
            base_data_path: 包含spring_festival数据文件夹的基础路径
            device: PyTorch设备 ('cpu', 'cuda', 'mps')
            exclude_intra_flows: 是否排除内部流（省内流动）
        """
        self.base_data_path = base_data_path
        self.device = torch.device(device)
        self.exclude_intra_flows = exclude_intra_flows
        self.province_names = None
        self.num_regions = None
        
    def get_available_years(self) -> List[int]:
        """
        获取可用的年份列表
        
        Returns:
            可用年份的列表，按升序排列
        """
        years = []
        for folder in os.listdir(self.base_data_path):
            if folder.startswith('spring_festival_') and folder.endswith('_data'):
                try:
                    year = int(folder.split('_')[2])
                    years.append(year)
                except (IndexError, ValueError):
                    continue
        return sorted(years)
    
    def _load_single_csv(self, csv_path: str) -> Tuple[pd.DataFrame, datetime]:
        """
        加载单个CSV文件并提取时间信息
        
        Args:
            csv_path: CSV文件路径
            
        Returns:
            (迁移矩阵DataFrame, 日期对象)
        """
        # 从文件名提取日期
        filename = os.path.basename(csv_path)
        # 假设文件名格式: absolute_migration_matrix_YYYYMMDD.csv
        date_str = filename.split('_')[-1].replace('.csv', '')
        date_obj = datetime.strptime(date_str, '%Y%m%d')
        
        # 读取CSV文件
        df = pd.read_csv(csv_path, index_col=0)
        
        # 第一次读取时保存省份名称
        if self.province_names is None:
            self.province_names = list(df.columns)
            self.num_regions = len(self.province_names)
            print(f"检测到 {self.num_regions} 个地区: {self.province_names[:5]}...")
        
        return df, date_obj
    
    def load_year_data(self, year: int, day_start: Optional[int] = None, day_end: Optional[int] = None) -> Tuple[torch.Tensor, List[datetime], List[str]]:
        """
        加载指定年份的迁移数据，可选择特定天数范围
        
        Args:
            year: 年份
            day_start: 开始天数（从1开始，包含），如果为None则从第1天开始
            day_end: 结束天数（包含），如果为None则到最后一天
            
        Returns:
            (migration_tensor, date_list, province_names)
            - migration_tensor: 形状为 (1, T, n, n) 的张量
            - date_list: 对应的日期列表
            - province_names: 省份名称列表
        """
        # 构建数据文件夹路径
        data_folder = os.path.join(self.base_data_path, f'spring_festival_{year}_data', 'daily_matrices')
        
        if not os.path.exists(data_folder):
            raise FileNotFoundError(f"数据文件夹不存在: {data_folder}")
        
        # 获取所有CSV文件
        csv_files = glob.glob(os.path.join(data_folder, "absolute_migration_matrix_*.csv"))
        
        if not csv_files:
            raise FileNotFoundError(f"在 {data_folder} 中未找到CSV文件")
        
        print(f"找到 {len(csv_files)} 个CSV文件用于 {year} 年")
        
        # 加载所有文件并按日期排序
        data_list = []
        for csv_file in csv_files:
            try:
                df, date_obj = self._load_single_csv(csv_file)
                data_list.append((date_obj, df))
            except Exception as e:
                warnings.warn(f"跳过文件 {csv_file}: {e}")
                continue
        
        # 按日期排序
        data_list.sort(key=lambda x: x[0])
        
        # 提取排序后的数据
        dates = [item[0] for item in data_list]
        matrices = [item[1] for item in data_list]
        
        # 应用天数范围选择
        if day_start is not None or day_end is not None:
            total_days = len(dates)
            
            # 设置默认值
            if day_start is None:
                day_start = 1
            if day_end is None:
                day_end = total_days
            
            # 验证天数范围
            if day_start < 1 or day_start > total_days:
                raise ValueError(f"开始天数 {day_start} 超出范围 [1, {total_days}]")
            if day_end < 1 or day_end > total_days:
                raise ValueError(f"结束天数 {day_end} 超出范围 [1, {total_days}]")
            if day_start > day_end:
                raise ValueError(f"开始天数 {day_start} 不能大于结束天数 {day_end}")
            
            # 转换为0基索引
            start_idx = day_start - 1
            end_idx = day_end
            
            # 选择指定天数范围
            dates = dates[start_idx:end_idx]
            matrices = matrices[start_idx:end_idx]
            
            print(f"选择了 {year} 年第 {day_start} 到第 {day_end} 天的数据:")
            print(f"  - 原始天数: {total_days}")
            print(f"  - 选择天数: {len(dates)}")
            print(f"  - 日期范围: {dates[0].strftime('%Y-%m-%d')} 到 {dates[-1].strftime('%Y-%m-%d')}")
        
        # 转换为numpy数组，然后转为torch张量
        T = len(matrices)  # 时间步数
        n = self.num_regions  # 地区数
        
        # 创建张量 (T, n, n)
        tensor_data = np.zeros((T, n, n))
        
        for t, matrix in enumerate(matrices):
            # 确保矩阵是数值型的
            numeric_matrix = matrix.values.astype(float)
            tensor_data[t] = numeric_matrix
        
        # 转换为torch张量并添加批次维度: (1, T, n, n)
        migration_tensor = torch.tensor(tensor_data, dtype=torch.float32, device=self.device).unsqueeze(0)
        
        print(f"成功加载 {year} 年数据:")
        print(f"  - 时间步数: {T}")
        print(f"  - 地区数: {n}")
        print(f"  - 张量形状: {migration_tensor.shape}")
        print(f"  - 日期范围: {dates[0].strftime('%Y-%m-%d')} 到 {dates[-1].strftime('%Y-%m-%d')}")
        
        return migration_tensor, dates, self.province_names
    
    def load_multiple_years(self, years: List[int], day_start: Optional[int] = None, day_end: Optional[int] = None) -> Tuple[torch.Tensor, List[datetime], List[str]]:
        """
        加载多个年份的数据并合并，可选择特定天数范围
        
        Args:
            years: 年份列表
            day_start: 开始天数（从1开始，包含），如果为None则从第1天开始
            day_end: 结束天数（包含），如果为None则到最后一天
            
        Returns:
            (combined_tensor, combined_dates, province_names)
            - combined_tensor: 形状为 (1, T_total, n, n) 的合并张量
            - combined_dates: 合并的日期列表
            - province_names: 省份名称列表
        """
        all_tensors = []
        all_dates = []
        
        for year in years:
            tensor, dates, _ = self.load_year_data(year, day_start, day_end)
            # 移除批次维度以便合并
            all_tensors.append(tensor.squeeze(0))
            all_dates.extend(dates)
        
        # 沿时间维度合并
        combined_tensor = torch.cat(all_tensors, dim=0).unsqueeze(0)  # 重新添加批次维度
        
        print(f"合并了 {len(years)} 年的数据:")
        print(f"  - 总时间步数: {combined_tensor.shape[1]}")
        print(f"  - 最终张量形状: {combined_tensor.shape}")
        
        if day_start is not None or day_end is None:
            print(f"  - 选择了所有年份的第 {day_start or 1} 到第 {day_end or '最后'} 天")
        
        return combined_tensor, all_dates, self.province_names
    
    def prepare_for_generalized_slx(self, years: Optional[List[int]] = None, day_start: Optional[int] = None, day_end: Optional[int] = None) -> Dict:
        """
        为Generalized SLX模型准备数据
        
        Args:
            years: 要加载的年份列表，如果为None则加载所有可用年份
            day_start: 开始天数（从1开始，包含），如果为None则从第1天开始
            day_end: 结束天数（包含），如果为None则到最后一天
            
        Returns:
            包含模型所需数据的字典
        """
        if years is None:
            years = self.get_available_years()
        
        if not years:
            raise ValueError("没有找到可用的年份数据")
        
        # 加载数据
        migration_tensor, dates, province_names = self.load_multiple_years(years, day_start, day_end)
        
        # 如果需要排除内部流，处理迁移张量
        y_inter = None
        if self.exclude_intra_flows:
            # 创建排除内部流的张量
            n = self.num_regions
            T = migration_tensor.shape[1]
            
            # 注意：CSV文件格式是"横轴为迁出地，纵轴为目的地"
            # 所以migration_tensor是 [1, T, destination, origin]
            # 需要转置为 [1, T, origin, destination] 以匹配特征向量的索引顺序
            migration_tensor_transposed = migration_tensor.transpose(2, 3)  # 转置为 [1, T, origin, destination]
            
            # 创建区域间流的索引 (origin, destination)
            inter_flow_indices = []
            for i in range(n):
                for j in range(n):
                    if i != j:  # 排除内部流
                        inter_flow_indices.append((i, j))
            
            # 提取区域间流数据，形状从 (1, T, n, n) 变为 (1, T, n*(n-1))
            y_inter = torch.zeros(1, T, len(inter_flow_indices), device=self.device)
            for t in range(T):
                for idx, (origin, dest) in enumerate(inter_flow_indices):
                    y_inter[0, t, idx] = migration_tensor_transposed[0, t, origin, dest]
        
        # 准备模型数据字典
        model_data = {
            'y': migration_tensor,  # 形状: (1, T, n, n)
            'dates': dates,
            'province_names': province_names,
            'num_regions': self.num_regions,
            'num_periods': migration_tensor.shape[1],
            'device': self.device,
            'years': years,
            'exclude_intra_flows': self.exclude_intra_flows
        }
        
        # 如果排除内部流，添加相应数据
        if self.exclude_intra_flows and y_inter is not None:
            model_data.update({
                'y_inter': y_inter,  # 形状: (1, T, n*(n-1))
                'num_inter_flows': len(inter_flow_indices),
                'inter_flow_indices': inter_flow_indices
            })
        
        # 计算一些统计信息
        model_data['statistics'] = {
            'mean_flow': float(migration_tensor.mean()),
            'std_flow': float(migration_tensor.std()),
            'max_flow': float(migration_tensor.max()),
            'min_flow': float(migration_tensor.min()),
            'total_flows': float(migration_tensor.sum())
        }
        
        print("为Generalized SLX模型准备的数据统计:")
        for key, value in model_data['statistics'].items():
            print(f"  - {key}: {value:.4f}")
        
        return model_data
    
    def save_processed_data(self, data: Dict, output_path: str):
        """
        保存处理后的数据
        
        Args:
            data: 处理后的数据字典
            output_path: 输出文件路径
        """
        # 创建输出目录
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 保存数据
        torch.save(data, output_path)
        print(f"数据已保存到: {output_path}")
    
    def load_processed_data(self, input_path: str) -> Dict:
        """
        加载已处理的数据
        
        Args:
            input_path: 输入文件路径
            
        Returns:
            数据字典
        """
        data = torch.load(input_path, map_location=self.device)
        print(f"数据已从 {input_path} 加载")
        return data


def main():
    """
    示例使用方法
    """
    # 设置基础路径
    base_path = "/Users/ziyingsheng/Desktop/deep-learning/Variational Inference/baiduqianxi"
    
    # 创建数据处理器
    processor = SpringFestivalDataProcessor(base_path, device='cpu')
    
    # 查看可用年份
    available_years = processor.get_available_years()
    print(f"可用年份: {available_years}")
    
    # 处理数据
    try:
        # 加载所有可用年份的数据
        model_data = processor.prepare_for_generalized_slx(years=available_years)
        
        # 保存处理后的数据
        output_path = "/Users/ziyingsheng/Desktop/deep-learning/Variational Inference/model/processed_spring_festival_data.pt"
        processor.save_processed_data(model_data, output_path)
        
        print("\n数据处理完成!")
        print(f"迁移张量形状: {model_data['y'].shape}")
        print(f"覆盖年份: {model_data['years']}")
        print(f"时间范围: {model_data['dates'][0].strftime('%Y-%m-%d')} 到 {model_data['dates'][-1].strftime('%Y-%m-%d')}")
        
    except Exception as e:
        print(f"处理数据时出错: {e}")


if __name__ == "__main__":
    main()
