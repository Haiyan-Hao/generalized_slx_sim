# 模型文件夹说明

本文件夹包含了Generalized SLX SIM的核心实现代码。

## 核心文件结构

## 实验notebook
- `Model_Comparison_Analysis.ipynb` - 包含了除数据爬取外的所有模块的运行
  - 原始实验：对数化因变量 + 对数化解释变量
  - 修改版实验：对数化因变量 + 原始解释变量

### 数据处理模块
- `auxiliary_data_processor.py` - 辅助数据处理器，处理GDP、人口、位置数据
- `spring_festival_data_processor.py` - 春节迁移数据处理器
- `data_utils.py` - 数据处理工具函数

### 模型实现
- `base_models.py` - 基础模型类和数据预处理器
- `sim_solver.py` - SIM模型求解器
- `slx_solver.py` - SLX模型求解器
- `g_slx_solver.py` - 广义SLX模型求解器（使用mask约束的权重矩阵）

### 集成运行器
- `integrated_model_runner.py` - 集成模型运行器，统一运行和比较所有模型
- `example_usage.py` - 使用示例，展示如何运行SIM、SLX和广义SLX模型

### 辅助文档
- `README_auxiliary_data.md` - 辅助数据处理器的详细说明

## 预处理数据文件
- `processed_auxiliary_data_with_intra.pt` - 包含内部流的辅助数据（内部流均为0）
- `processed_auxiliary_data_inter_only.pt` - 仅区域间流的辅助数据
- `processed_spring_festival_data.pt` - 春节迁移数据

## 快速开始

### 1. 处理数据
```python
# 处理辅助数据
from auxiliary_data_processor import AuxiliaryDataProcessor
processor = AuxiliaryDataProcessor()
processor.process_all_data()

# 处理迁移数据
from spring_festival_data_processor import SpringFestivalDataProcessor
mig_processor = SpringFestivalDataProcessor()
mig_processor.load_and_process_years([2023])
```

### 2. 运行模型
```python
from integrated_model_runner import IntegratedModelRunner

# 创建运行器
runner = IntegratedModelRunner(device="cpu", exclude_intra_flows=False)

# 加载数据
runner.load_auxiliary_data()
runner.load_migration_data([2023])

# 整合数据并运行模型
runner.integrate_data()
sim_results = runner.run_sim_model(num_epochs=100)
slx_results = runner.run_slx_model(num_epochs=100)
g_slx_results = runner.run_g_slx_model(num_epochs=100, alpha=1.0)

# 比较结果
runner.compare_models()
```

### 3. 运行示例
```bash
cd model
python example_usage.py
```

## 模型特点

### 数据预处理
- 自动处理编码问题（GBK、GB2312、UTF-8）
- 省份名称标准化
- 支持内部流的包含/排除选项
- 对数化和标准化处理
- 支持两种数据变换方式：
  - 原始实验：对数化因变量 + 对数化解释变量
  - 修改版实验：对数化因变量 + 原始解释变量

### 模型功能
- **SIM模型**: 基础空间交互模型
- **SLX模型**: 包含空间滞后项的模型
- **广义SLX模型**: 可学习权重矩阵的SLX模型（使用mask约束）
- **模型比较**: 自动ELBO比较和参数解释

### 数据规模处理
- 迁移流量校正（除以0.0000324）

## 实验对比分析

### 数据变换方式对比
1. **原始实验设置**：
   - 因变量：对数化迁移流 (log-transformed migration flows)
   - 解释变量：对数化人口、GDP、距离 (log-transformed explanatory variables)
   - 特征名称：['intercept', 'log_pop_o', 'log_pcgdp_o', 'log_pop_d', 'log_pcgdp_d', 'log_distance']

2. **修改版实验设置**：
   - 因变量：对数化迁移流 (log-transformed migration flows)
   - 解释变量：原始人口、GDP、距离 (non-log-transformed explanatory variables)
   - 特征名称：['intercept', 'pop_o', 'pcgdp_o', 'pop_d', 'pcgdp_d', 'distance']

### 实验意义
- 比较不同数据预处理方式对模型性能的影响
- 验证数据变换在空间交互模型中的重要性
- 为实际应用提供数据预处理的最佳实践指导

## 注意事项

1. 运行前请确保已安装所有依赖包（见主目录requirements.txt）
2. 数据文件应放在相对路径的data文件夹中
3. 模型训练可能需要较长时间，建议使用GPU加速
4. 结果文件会自动保存到当前目录
5. 修改版实验需要先运行原始实验以获取对比数据
