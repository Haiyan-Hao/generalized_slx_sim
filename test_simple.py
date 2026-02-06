#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""简单测试脚本"""

import sys
from pathlib import Path

# 添加当前目录到路径
sys.path.insert(0, str(Path(__file__).parent))

print("开始测试...")

# 测试导入
try:
    print("\n1. 测试导入...")
    from gsim_package import SIMSolver, SLXSolver, GSLXSolver
    from gsim_package import SpringFestivalProcessor, AuxiliaryProcessor
    print("   ✅ 导入成功")
except Exception as e:
    print(f"   ❌ 导入失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 测试数据路径
try:
    print("\n2. 测试数据路径...")
    data_path = Path(__file__).parent / "gsim_package" / "data" / "baiduqianxi"
    print(f"   数据路径: {data_path}")
    print(f"   路径存在: {data_path.exists()}")
    
    if data_path.exists():
        # 列出可用年份
        years = [d.name for d in data_path.iterdir() if d.is_dir() and d.name.startswith('spring_festival_')]
        print(f"   找到年份文件夹: {years}")
except Exception as e:
    print(f"   ❌ 路径检查失败: {e}")

# 测试数据加载
try:
    print("\n3. 测试数据加载...")
    data_path = Path(__file__).parent / "gsim_package" / "data" / "baiduqianxi"
    
    if data_path.exists():
        processor = SpringFestivalProcessor(
            base_data_path=str(data_path),
            device="cpu"
        )
        
        available_years = processor.get_available_years()
        print(f"   ✅ 可用年份: {available_years}")
        
        if available_years:
            # 测试加载少量数据
            print(f"\n   测试加载 {available_years[0]} 年的前2天数据...")
            tensor, dates, provinces = processor.load_year_data(
                available_years[0],
                day_start=1,
                day_end=2
            )
            print(f"   ✅ 数据加载成功！")
            print(f"      张量形状: {tensor.shape}")
            print(f"      日期数量: {len(dates)}")
            print(f"      省份数量: {len(provinces)}")
    else:
        print("   ⚠️  数据路径不存在，跳过数据加载测试")
        
except Exception as e:
    print(f"   ❌ 数据加载失败: {e}")
    import traceback
    traceback.print_exc()

print("\n测试完成！")

