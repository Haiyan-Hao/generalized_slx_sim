#!/bin/bash

# G_SIM虚拟环境激活脚本
# 使用方法: source activate.sh

echo "🚀 激活G_SIM虚拟环境..."
source venv/bin/activate

echo "✅ 虚拟环境已激活!"
echo "📦 已安装的主要库:"
echo "   - PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "   - Pyro: $(python -c 'import pyro; print(pyro.__version__)')"
echo "   - NumPy: $(python -c 'import numpy; print(numpy.__version__)')"
echo "   - Pandas: $(python -c 'import pandas; print(pandas.__version__)')"
echo ""
echo "💡 使用提示:"
echo "   - 运行Jupyter: jupyter lab"
echo "   - 运行demo: python model/demo_models.py"
echo "   - 退出环境: deactivate"
