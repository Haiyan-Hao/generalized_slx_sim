# G_SLX_SIM: Generalized Spatial Lag Interaction Models

这是一个基于隐变量贝叶斯模型和变分推断的广义空间交互模型项目，专门用于分析和建模空间迁移流数据。项目实现了多种空间计量经济学模型，包括SIM、SLX和广义SLX模型。

## 🎯 项目概述

### 🔬 核心实验设计
- **📊 数值模拟实验** (`Generalized_SIM_8_SLX.ipynb`): 通过模拟数据验证模型的参数还原能力
- **🌍 实证分析实验** (`Model_Comparison_Analysis.ipynb`): 使用真实百度迁徙数据验证模型的实用性和预测能力

### 主要功能
- **多种空间交互模型**: SIM、SLX SIM、Generalized SLX SIM
- **深度学习框架**: 基于PyTorch和Pyro的概率编程
- **双重验证体系**: 数值模拟 + 实证分析
- **数据处理**: 春节期间省际人口迁移数据的处理和分析
- **辅助数据处理**: GDP、人口、位置等辅助数据的综合处理
- **空间权重矩阵**: 基于地理距离的k-最近邻权重矩阵构建
- **可视化分析**: 丰富的数据可视化和模型结果展示
- **网络爬虫**: 百度迁徙数据的自动采集

### 技术栈
- **深度学习**: PyTorch ≥2.0.0, Pyro-PPL ≥1.8.0
- **科学计算**: NumPy ≥1.21.0, SciPy ≥1.7.0, Pandas ≥1.3.0
- **可视化**: Matplotlib ≥3.5.0, Seaborn ≥0.11.0
- **网络爬虫**: Requests ≥2.25.0, BeautifulSoup4 ≥4.9.0
- **开发环境**: Jupyter ≥1.0.0, IPython ≥6.0.0, IPyWidgets ≥7.6.0
- **工具库**: tqdm ≥4.62.0, OpenPyXL ≥3.0.0
- **开发工具**: pytest ≥6.0.0, Black ≥21.0.0

## 📁 项目结构

```
G_SIM/
├── README.md                          # 项目说明文档
├── requirements.txt                   # Python依赖库列表
├── activate.sh                       # 虚拟环境激活脚本
├── venv/                             # Python虚拟环境
├── Generalized_SIM_8_SLX.ipynb      # 主要的数值模拟实验笔记本
├── distribution_analysis.py          # 数据分布分析脚本
├── distribution_analysis.png         # 数据分布分析结果图
│
├── model/                            # 实证-核心模型模块
│   ├── __init__.py                   # 模块初始化
│   ├── Model_Comparison_Analysis.ipynb   # 主要的实证实验笔记本
│   ├── base_models.py                # 基础模型类
│   ├── sim_solver.py                 # SIM模型求解器
│   ├── slx_solver.py                 # SLX模型求解器
│   ├── g_slx_solver.py               # 广义SLX模型求解器
│   ├── integrated_model_runner.py    # 集成模型运行器
│   ├── example_usage.py              # 使用示例脚本
│   ├── model_utils.py                # 模型工具函数
│   ├── data_utils.py                 # 数据工具
│   ├── spring_festival_data_processor.py  # 春节数据处理器
│   ├── auxiliary_data_processor.py   # 辅助数据处理器
│   ├── od_do_plotter.py              # OD/DO矩阵可视化工具
│   ├── od_matrix_visualizer.py       # OD矩阵可视化工具
│   ├── weight_matrix_visualizer.py   # 权重矩阵可视化工具
│   ├── processed_spring_festival_data.pt  # 处理后的春节数据
│   ├── processed_auxiliary_data_with_intra.pt  # 包含内部流的辅助数据
│   ├── processed_auxiliary_data_inter_only.pt  # 仅区域间流的辅助数据
│   ├── model_comparison_with_intra.pt  # 包含内部流的模型比较结果
│   ├── model_comparison_inter_only.pt  # 仅区域间流的模型比较结果
│   ├── model_comparison_log_flows_only.pt  # 对数化流实验比较结果
│   ├── comprehensive_model_analysis.pt  # 综合模型分析结果
│   ├── README.md                     # 模型模块说明
│   ├── README_auxiliary_data.md      # 辅助数据处理说明
│   ├── od_do_plots/                  # OD/DO矩阵可视化结果
│   │   ├── g_slx_W1_weight_matrix_DO.png
│   │   ├── g_slx_W1_weight_matrix_OD.png
│   │   ├── g_slx_W2_weight_matrix_DO.png
│   │   ├── g_slx_W2_weight_matrix_DO.png
│   │   ├── multi_year_average_od_matrix_DO.png
│   │   ├── multi_year_average_od_matrix_OD.png
│   │   ├── slx_8nn_weight_matrix_DO.png
│   │   └── slx_8nn_weight_matrix_OD.png
│   ├── average_od_matrix.png         # 平均OD矩阵图
│   ├── weight_matrices_comparison.png  # 权重矩阵比较图
│   ├── weight_matrices_differences.png  # 权重矩阵差异图
│   └── yearly_od_matrices_comparison.png  # 年度OD矩阵比较图
│
├── data/                             # 实证-解释变量数据
│   ├── gdp.csv                       # GDP数据
│   ├── pop.csv                       # 人口数据
│   └── location.csv                  # 省份经纬度数据
│
└── baiduqianxi/                      # 实证-百度迁徙数据
    ├── crawler.py                    # 爬虫主程序
    ├── crawl_spring_festival.py      # 春节数据爬取
    ├── README_spring_festival.md     # 爬虫使用说明
    ├── spring_festival_2023_data/    # 2023年春节数据
    ├── spring_festival_2024_data/    # 2024年春节数据
    └── spring_festival_2025_data/    # 2025年春节数据
```

## 🔬 核心实验笔记本

### 📊 数值模拟实验 (`Generalized_SIM_8_SLX.ipynb`)

**目的**: 通过蒙特卡洛模拟验证模型的理论性质和估计精度

**主要内容**:
- **模型规格**: 定义SIM、SLX SIM、SDM SIM、Generalized SLX SIM四种模型
- **参数设置**: 30个区域、50个时间期的模拟参数配置
- **数据生成**: 基于邻接、距离、经济三种权重矩阵的模拟数据生成
- **模型求解**: 变分推断框架下的贝叶斯估计
- **结果分析**: 参数估计精度、模型收敛性、ELBO比较
- **OLS对比**: 与普通最小二乘法的性能对比

**实验设计**:
- 三种空间权重矩阵类型（邻接、距离、经济）
- 四种模型规格的全面对比
- 贝叶斯推断 vs 经典估计方法

### 🌍 实证分析实验 (`Model_Comparison_Analysis.ipynb`)

**目的**: 使用真实百度迁徙数据验证模型的实用性和预测能力

**主要内容**:
- **数据概览**: 2023-2025年春节期间省际人口迁移数据分析
- **OD矩阵分析**: 年度对比、多年平均、统计特征分析
- **模型对比**: SIM、SLX SIM、Generalized SLX SIM在真实数据上的表现
- **权重矩阵对比**: 不同空间权重矩阵的差异和影响分析
- **可视化分析**: 展示迁移流热力图和权重矩阵估计结果

**数据来源**:
- **百度迁徙数据**: 2023-2025年春节期间每日跨省人口数据
- **社会经济变量**: 2022-2024年各省GDP、人口数据
- **地理距离**: 省会城市间直线距离（Haversine公式计算）

**分析维度**:
- 包含内部流 vs 仅区域间流的模型对比
- 不同年份数据的稳定性分析
- 空间权重矩阵的结构和影响分析

### 🔬 扩展实验设计

#### 📊 数据变换对比实验
- **分布分析** (`distribution_analysis.py`): 自动分析GDP、人口、距离等变量的分布特征
- **正态性检验**: 支持Shapiro-Wilk、Jarque-Bera等多种正态性检验方法

#### 🎨 可视化分析工具
- **OD/DO矩阵可视化** (`od_do_plotter.py`): 专业的空间交互矩阵热力图
- **权重矩阵可视化** (`weight_matrix_visualizer.py`): 空间权重矩阵的对比和差异分析
- **年度对比分析**: 多年份数据的对比可视化
- **模型结果可视化**: 自动生成模型性能对比图表

## 🚀 快速开始

### 1. 环境配置

#### 选项A: 使用已有虚拟环境（仅限本机开发）
```bash
# 进入项目目录
cd "G_SIM"

# 激活虚拟环境（推荐方式）
source activate.sh

# 或手动激活
source venv/bin/activate
```

#### 选项B: 创建新的虚拟环境（推荐给其他用户）
```bash
# 进入项目目录
cd "your/path/to/G_SIM"

# 创建新的虚拟环境
python -m venv venv

# 激活虚拟环境
source venv/bin/activate  # Linux/macOS
# 或
venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 运行核心实验笔记本

```bash
# 启动Jupyter Lab
jupyter lab

# 🔬 运行核心实验笔记本
# 1. 数值模拟实验 (推荐首先运行)
# Generalized_SIM_8_SLX.ipynb

# 2. 实证分析实验 (需要先处理数据)
# model/Model_Comparison_Analysis.ipynb
```

### 3. 运行演示脚本

```bash
# 运行模型演示
python model/example_usage.py

# 运行集成演示
python model/integrated_model_runner.py
```

### 4. 数据处理和分析

```bash
# 处理春节迁移数据
python model/spring_festival_data_processor.py

# 处理辅助数据（GDP、人口、位置等）
python model/auxiliary_data_processor.py

# 数据分布分析
python distribution_analysis.py

# 修复笔记本格式问题
python fix_notebook.py

# 爬取新的迁移数据
cd baiduqianxi
python crawl_spring_festival.py
```

### 5. 可视化分析

```bash
# OD/DO矩阵可视化
python model/od_do_plotter.py

# 权重矩阵可视化
python model/weight_matrix_visualizer.py

# OD矩阵可视化
python model/od_matrix_visualizer.py
```

## 🔬 实验方法论

### 双重验证体系

本项目采用**理论验证 + 实证验证**的双重实验设计，确保模型的可靠性和实用性：

#### 📊 数值模拟验证 (`Generalized_SIM_8_SLX.ipynb`)
- **目的**: 验证模型的理论性质和估计精度
- **方法**: 模拟数据，已知真实参数
- **评估**: 参数估计偏差、收敛性、ELBO比较
- **优势**: 可控环境，理论性质可验证

#### 🌍 实证分析验证 (`Model_Comparison_Analysis.ipynb`)
- **目的**: 验证模型在真实数据上的实用性
- **方法**: 真实百度迁徙数据，未知真实参数
- **评估**: 预测精度、模型稳定性、空间模式识别
- **优势**: 真实场景，实用价值可验证

### 实验设计优势
- **互补性**: 理论验证 + 实证验证相互补充
- **全面性**: 覆盖模型的理论性质和实用性能
- **可重复性**: 详细的实验步骤和参数设置
- **可扩展性**: 易于添加新的模型和数据集

## 🔬 模型说明

### 1. SIM模型 (Spatial Interaction Model)
基础的空间交互模型：
```
y = α + X_o*β_o + X_d*β_d + γ*g + ε
```

### 2. SLX模型 (Spatial Lag of X)
包含空间滞后项的模型：
```
y = α + X_o*β_o + X_d*β_d + W_o*X_o*θ_o + W_d*X_d*θ_d + γ*g + ε
```

### 3. 广义SLX模型 (Generalized SLX)
使用自适应权重矩阵的广义模型：
```
y = α + X_o*β_o + X_d*β_d + W_xo*X_o*θ_o + W_xd*X_d*θ_d + γ*g + ε
```

### 关键特性
- **变分推断**: 使用Pyro进行贝叶斯推断
- **GPU加速**: 支持CUDA和MPS加速
- **空间权重**: 多种空间权重矩阵构建方法
- **集成运行器**: 统一的模型训练和比较框架
- **可视化工具**: 专业的模型结果可视化

### 模型实现架构

#### 核心求解器
- **`sim_solver.py`**: SIM模型求解器，包含SIMModel和SIMSolver类
- **`slx_solver.py`**: SLX模型求解器，包含SLXModel和SLXSolver类  
- **`g_slx_solver.py`**: 广义SLX模型求解器，支持可学习权重矩阵

#### 集成框架
- **`integrated_model_runner.py`**: 集成模型运行器，统一管理所有模型的训练和比较
- **`base_models.py`**: 基础模型类和训练框架
- **`model_utils.py`**: 模型工具函数和辅助方法

#### 数据处理
- **`spring_festival_data_processor.py`**: 春节迁移数据处理器
- **`auxiliary_data_processor.py`**: 辅助数据处理器
- **`data_utils.py`**: 数据工具函数

#### 可视化工具
- **`od_do_plotter.py`**: OD/DO矩阵可视化工具
- **`od_matrix_visualizer.py`**: OD矩阵可视化工具
- **`weight_matrix_visualizer.py`**: 权重矩阵可视化工具

## 📊 数据说明

### 春节迁移数据
- **数据源**: 百度迁徙平台
- **时间范围**: 2023-2025年春节期间
- **空间范围**: 中国31个省级行政区
- **数据格式**: 31×31的O-D矩阵

### 辅助数据
- **GDP数据**: 各省份地区生产总值（2022-2024年）
- **人口数据**: 各省份年末常住人口（2022-2024年）
- **位置数据**: 各省份经纬度坐标
- **空间权重**: 基于地理距离的k-最近邻权重矩阵

### 春节数据结构
```python
{
    'y': torch.Tensor,           # 迁移张量 (1, T, n, n)
    'dates': List[datetime],     # 日期列表
    'province_names': List[str], # 省份名称
    'num_regions': int,          # 地区数量 (31)
    'num_periods': int,          # 时间步数
    'device': torch.device,      # 计算设备
    'years': List[int],          # 包含年份
    'statistics': Dict           # 统计信息
}
```

### 辅助数据结构
```python
{
    'n_provinces': int,          # 省份数量 (31)
    'T': int,                    # 时间期数 (2)
    'flow_years': List[int],     # 流年份 [2023, 2024]
    'data_years': List[int],     # 数据年份 [2022, 2023]
    'distance_matrix': torch.Tensor,  # 距离矩阵 (31×31)
    'W_matrix': torch.Tensor,    # 空间权重矩阵 (31×31)
    'mask_matrix': torch.Tensor, # mask矩阵 (31×31)
    'W_o': torch.Tensor,         # Origin权重矩阵 (961×961)
    'W_d': torch.Tensor,         # Destination权重矩阵 (961×961)
    'gdp_o': torch.Tensor,       # Origin GDP (T×31×31)
    'pop_o': torch.Tensor,       # Origin 人口 (T×31×31)
    'pcgdp_o': torch.Tensor,     # Origin 人均GDP (T×31×31)
    'gdp_d': torch.Tensor,       # Destination GDP (T×31×31)
    'pop_d': torch.Tensor,       # Destination 人口 (T×31×31)
    'pcgdp_d': torch.Tensor,     # Destination 人均GDP (T×31×31)
    # 对应的向量格式 (T×961)
    'gdp_o_vec': torch.Tensor, 'pop_o_vec': torch.Tensor, ...
}
```

## 🛠️ 开发指南

### 环境要求
- Python 3.9+
- PyTorch 2.0+
- Pyro 1.8+
- 16GB+ RAM (推荐)
- GPU支持 (可选)

### 安装依赖

**注意**: 虚拟环境(venv/)文件夹包含特定于系统的二进制文件，不能跨机器直接使用。

#### 方法1: 使用pip（推荐）
```bash
# 确保虚拟环境已激活
source venv/bin/activate  # Linux/macOS
# 或 venv\Scripts\activate  # Windows

# 安装所有依赖
pip install -r requirements.txt
```

#### 方法2: 使用conda（可选）
```bash
# 如果你使用conda环境
conda create -n gsim python=3.9
conda activate gsim
pip install -r requirements.txt
```

#### 依赖检查
```bash
# 验证核心包是否正确安装
python -c "import torch, pyro, pandas, numpy; print('✅ 核心依赖安装成功')"
```

## 📈 使用示例

### 基本模型训练

```python
from model.slx_solver import train_slx_model
from model.data_utils import quick_load_spring_data

# 加载数据
data = quick_load_spring_data(years=[2023, 2024])

# 训练SLX模型
results = train_slx_model(
    y=data['y'],
    num_regions=data['num_regions'],
    num_periods=data['num_periods'],
    device=data['device']
)

# 查看结果
print(f"模型ELBO: {results['final_elbo']:.4f}")
print(f"训练时间: {results['training_time']:.2f}秒")
```

### 辅助数据处理

```python
from model.auxiliary_data_processor import AuxiliaryDataProcessor

# 创建辅助数据处理器
processor = AuxiliaryDataProcessor(data_dir="data", device="cpu")

# 处理所有辅助数据
processed_data = processor.process_all_data(flow_years=[2023, 2024, 2025])

# 保存处理结果
processor.save_processed_data(processed_data)

# 加载已处理的数据
data = AuxiliaryDataProcessor.load_processed_data("./processed_auxiliary_data.pt")

# 查看数据信息
print(f"省份数量: {data['n_provinces']}")
print(f"距离矩阵形状: {data['distance_matrix'].shape}")
print(f"W矩阵非零元素: {(data['W_matrix'] > 0).sum()}")
```

### 数据可视化

```python
from model.data_utils import visualize_migration_data, analyze_migration_patterns

# 春节数据分析
analysis = analyze_migration_patterns(data)
print(f"峰值日期: {analysis['peak_day']}")

# 可视化春节数据
visualize_migration_data(data, save_path="migration_visualization.png")

# OD/DO矩阵可视化
from model.od_do_plotter import ODDOPlotter
plotter = ODDOPlotter()
plotter.plot_od_do_matrices(data, save_dir="od_do_plots/")

# 权重矩阵可视化
from model.weight_matrix_visualizer import WeightMatrixVisualizer
viz = WeightMatrixVisualizer()
viz.compare_weight_matrices(data, save_path="weight_comparison.png")

# 数据分布分析
python distribution_analysis.py  # 自动生成分布分析图表
```

### 模型比较

#### 数值模拟实验
```python
# 在 Generalized_SIM_8_SLX.ipynb 中运行
# 自动比较四种模型在模拟数据上的性能
# - SIM, SLX SIM, Generalized SLX SIM
# - 三种权重矩阵类型（邻接、距离、经济）
# - 贝叶斯推断 vs OLS估计
```

#### 实证分析实验
```python
# 在 Model_Comparison_Analysis.ipynb 中运行
from model.integrated_model_runner import IntegratedModelRunner

# 创建集成模型运行器
runner = IntegratedModelRunner(device='cpu')

# 训练所有模型并比较结果
results = runner.train_all_models()

# 生成对比分析报告
runner.compare_models(results)
```

#### 数据分布分析实验
```python
# 运行数据分布分析脚本
python distribution_analysis.py

# 该脚本将自动：
# 1. 加载GDP、人口、距离数据
# 2. 进行正态性检验（Shapiro-Wilk、Jarque-Bera等）
# 3. 生成分布可视化图表
# 4. 输出统计检验结果
# 5. 保存分析结果到 distribution_analysis.png
```

## 🔧 配置说明

### GPU配置
```python
# 自动检测设备
import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")  # Apple Silicon
else:
    device = torch.device("cpu")
```

### 模型参数
主要可调参数包括：
- `learning_rate`: 学习率 (默认: 0.01)
- `num_epochs`: 训练轮数 (默认: 1000)
- `patience`: 早停耐心值 (默认: 100)
- `batch_size`: 批次大小 (默认: 1)

## 📋 常见问题

### Q1: 内存不足怎么办？
A: 减少加载的年份数量，或使用更小的批次大小。

### Q2: GPU加速不工作？
A: 检查CUDA/MPS是否正确安装，或强制使用CPU模式。

### Q3: 数据加载失败？
A: 检查数据路径是否正确，确保数据文件存在。

### Q4: 模型收敛慢？
A: 尝试调整学习率或增加训练轮数。

### Q5: 辅助数据处理失败？
A: 检查data文件夹中是否存在gdp.csv、pop.csv、location.csv文件，并确保编码格式正确。

### Q6: 省份名称不匹配？
A: 数据处理器会自动标准化省份名称，如遇问题请检查validate_auxiliary_data.py的输出。

### Q7: 空间权重矩阵计算错误？
A: 确保location.csv中的经纬度数据格式正确，验证脚本会自动检查矩阵正确性。

### Q8: 下载项目后能直接使用venv文件夹吗？
A: **不能**。venv文件夹包含特定于系统的二进制文件，无法跨机器使用。请按照"环境配置"部分的"选项B"重新创建虚拟环境并安装依赖。

### Q9: 如何确认依赖安装成功？
A: 运行 `python -c "import torch, pyro, pandas, numpy; print('✅ 核心依赖安装成功')"` 来验证核心包是否正确安装。

## 🔗 相关资源

### 技术文档
- [PyTorch官方文档](https://pytorch.org/docs/)
- [Pyro编程指南](https://pyro.ai/examples/)
- [空间计量经济学](https://spatial-econometrics.com/)

## 📄 许可证

本项目采用MIT许可证。详见LICENSE文件。

## 👥 贡献指南

欢迎提交Issue和Pull Request！

1. Fork项目
2. 创建特性分支
3. 提交更改
4. 发起Pull Request

## 📞 联系方式

如有问题或建议，请通过以下方式联系：
- 创建GitHub Issue
- 发送邮件至项目维护者

---

**最后更新**: 2025年9月
**实验设计**: 数值模拟 + 实证分析 + 数据变换对比
**核心笔记本**: `Generalized_SIM_8_SLX.ipynb` (数值模拟) + `Model_Comparison_Analysis.ipynb` (实证分析)
**扩展实验**: 对数化流实验、数据分布分析、可视化工具
**Python版本**: 3.9+
**主要依赖**: PyTorch ≥2.0.0, Pyro-PPL ≥1.8.0
**新增功能**: 集成模型运行器、专业可视化工具、数据分布分析
