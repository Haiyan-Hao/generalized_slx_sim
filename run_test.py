#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运行测试"""

import sys
from pathlib import Path

# 添加当前目录到路径
sys.path.insert(0, str(Path(__file__).parent))

print("="*70)
print("G-SIM 包测试")
print("="*70)

# 测试1: 导入
print("\n[测试1] 测试包导入...")
try:
    from gsim_package import SIMSolver, SLXSolver, GSLXSolver
    from gsim_package import SpringFestivalProcessor, AuxiliaryProcessor
    print("✅ 导入成功")
except Exception as e:
    print(f"❌ 导入失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 测试2: 数据路径
print("\n[测试2] 检查数据路径...")
data_path = Path(__file__).parent / "gsim_package" / "data" / "baiduqianxi"
print(f"数据路径: {data_path}")
print(f"路径存在: {data_path.exists()}")

if data_path.exists():
    # 列出年份文件夹
    years = [d.name for d in data_path.iterdir() 
             if d.is_dir() and d.name.startswith('spring_festival_')]
    print(f"找到年份: {years}")
else:
    print("⚠️  数据路径不存在")

# 测试3: 数据加载
print("\n[测试3] 测试数据加载...")
if data_path.exists():
    try:
        processor = SpringFestivalProcessor(
            base_data_path=str(data_path),
            device="cpu"
        )
        
        available_years = processor.get_available_years()
        print(f"✅ 可用年份: {available_years}")
        
        if available_years:
            print(f"\n加载 {available_years[0]} 年的前2天数据...")
            tensor, dates, provinces = processor.load_year_data(
                available_years[0],
                day_start=1,
                day_end=2
            )
            print(f"✅ 数据加载成功！")
            print(f"   张量形状: {tensor.shape}")
            print(f"   日期: {dates[0].strftime('%Y-%m-%d')} 到 {dates[-1].strftime('%Y-%m-%d')}")
            print(f"   省份数量: {len(provinces)}")
            print(f"   前5个省份: {provinces[:5]}")
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        import traceback
        traceback.print_exc()
else:
    print("⚠️  跳过数据加载测试（路径不存在）")

print("\n" + "="*70)
print("测试完成！")
print("="*70)

