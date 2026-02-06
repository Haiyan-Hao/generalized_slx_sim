# 辅助数据处理器使用指南

## 概述

`auxiliary_data_processor.py` 是一个专门用于处理GDP、人口、位置等辅助数据的工具，为Generalized SIM建模做准备。该工具参考了`Generalized_SIM_8_SLX.ipynb`中的数据处理方法。

## 主要功能

### 1. 数据加载与清理
- 自动处理不同编码格式的CSV文件（支持GBK、GB2312、UTF-8）
- 标准化省份名称，统一格式
- 过滤无效数据行（如注释、数据来源说明等）

### 2. 空间数据处理
- **距离矩阵计算**：基于经纬度使用Haversine公式计算球面距离
- **W矩阵生成**：基于8-最近邻计算空间权重矩阵（行归一化）
- **Mask矩阵生成**：基于8-最近邻计算mask矩阵（不归一化）
- **Kronecker积权重矩阵**：计算W_o和W_d矩阵用于空间计量模型

### 3. 经济数据处理
- **Kronecker积计算**：为各年份各流生成对应的n×n特征矩阵
- **时间维度扩充**：将数据转换为T×n×n格式
- **数据滞后处理**：2022年数据对应2023年流，2023年数据对应2024年流

## 数据格式要求

### 输入数据文件
1. **gdp.csv**: GDP数据，包含前3行元数据需要跳过
2. **pop.csv**: 人口数据，包含前3行元数据需要跳过  
3. **location.csv**: 位置数据，包含经纬度信息

### 数据格式示例
```
地区,2024年,2023年,2022年
北京市,49843.1,47353.7,45222.4
天津市,18024.3,17211.8,16588.5
...
```

## 使用方法

### 基本使用
```python
from auxiliary_data_processor import AuxiliaryDataProcessor

# 创建处理器（包含内部流）
processor = AuxiliaryDataProcessor(
    data_dir="../data",
    device="cpu",  # 可选: "cuda", "mps"
    exclude_intra_flows=False  # 包含内部流
)

# 处理所有数据
processed_data = processor.process_all_data(flow_years=[2023, 2024])

# 保存结果
processor.save_processed_data(processed_data)
```

### 排除内部流使用
```python
# 创建处理器（排除内部流）
processor_inter = AuxiliaryDataProcessor(
    data_dir="../data",
    device="cpu",
    exclude_intra_flows=True  # 排除内部流
)

# 处理数据
processed_data_inter = processor_inter.process_all_data(flow_years=[2023, 2024])

# 查看维度变化
n = processed_data_inter['n_provinces']
print(f"原始流数量: {n}×{n} = {n*n}")
print(f"区域间流数量: {n}×{n-1} = {processed_data_inter['n_inter_flows']}")
print(f"W_o形状: {processed_data_inter['W_o'].shape}")
print(f"W_o_inter形状: {processed_data_inter['W_o_inter'].shape}")
```

### 加载已处理的数据
```python
data = AuxiliaryDataProcessor.load_processed_data("./processed_auxiliary_data.pt")
```

## 输出数据结构

### 基础信息
- `n_provinces`: 省份数量 (31)
- `province_names`: 省份名称列表
- `device`: 计算设备
- `flow_years`: 流数据对应年份 [2023, 2024]
- `data_years`: 经济数据年份 [2022, 2023]
- `T`: 时间期数 (2)

### 空间数据
- `distance_matrix`: (31×31) 省份间距离矩阵
- `W_matrix`: (31×31) 空间权重矩阵（8-最近邻，行归一化）
- `mask_matrix`: (31×31) mask矩阵（8-最近邻，不归一化）
- `W_o`: (961×961) Origin空间权重矩阵
- `W_d`: (961×961) Destination空间权重矩阵

### 经济数据（矩阵格式: T×n×n）
- `gdp_o`: Origin GDP
- `pop_o`: Origin 人口
- `pcgdp_o`: Origin 人均GDP
- `gdp_d`: Destination GDP  
- `pop_d`: Destination 人口
- `pcgdp_d`: Destination 人均GDP

### 经济数据（向量格式: T×n²）
- `gdp_o_vec`, `pop_o_vec`, `pcgdp_o_vec`: Origin特征向量
- `gdp_d_vec`, `pop_d_vec`, `pcgdp_d_vec`: Destination特征向量

## 数据验证

运行验证脚本检查数据质量：
```bash
python validate_auxiliary_data.py
```

验证内容包括：
- 数据完整性检查
- 空间权重矩阵正确性
- Kronecker积计算验证
- 矩阵与向量格式一致性
- 数据可视化

## 文件输出

1. **processed_auxiliary_data.pt**: 处理后的数据文件（7.5MB）
2. **auxiliary_data_visualization.png**: 数据可视化图表

## 注意事项

1. **省份名称匹配**: 自动处理不同数据源的省份名称格式差异
2. **编码处理**: 自动检测并处理GBK/UTF-8编码
3. **内存使用**: Kronecker积矩阵较大(961×961)，注意内存使用
4. **设备兼容**: 支持CPU/CUDA/MPS设备，默认使用CPU

## 技术细节

### Kronecker积计算
- Origin特征: `X_o = X ⊗ 1_n`
- Destination特征: `X_d = 1_n ⊗ X`
- 空间权重: `W_o = W ⊗ I_n`, `W_d = I_n ⊗ W`

### 距离计算
使用Haversine公式计算球面距离：
```
d = 2r × arcsin(√(sin²(Δφ/2) + cos(φ1)cos(φ2)sin²(Δλ/2)))
```

### k-最近邻选择
- W矩阵: 8-最近邻，行归一化
- Mask矩阵: 8-最近邻，保持原始值