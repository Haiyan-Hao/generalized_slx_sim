#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
春节期间省际人口迁移数据爬取脚本（绝对流量版本）

功能特性：
- 支持自定义年份和日期范围
- 爬取省际人口迁移流向数据和规模指数
- 计算绝对流量矩阵（流向比例 × 迁出规模指数）
- 输出格式：横轴为迁出地，纵轴为目的地的CSV矩阵
"""

import os
import json
import time
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
from crawler import BaiduMigrationCrawler, MigrationDataAnalyzer


class SpringFestivalConfig:
    """春节数据爬取配置类"""
    
    def __init__(self, year: int, start_date: str, end_date: str, description: str = None):
        """
        初始化配置
        
        Args:
            year: 春节年份
            start_date: 开始日期 (YYYYMMDD)
            end_date: 结束日期 (YYYYMMDD)
            description: 日期范围描述
        """
        self.year = year
        self.start_date = start_date
        self.end_date = end_date
        self.description = description or f"{start_date[:4]}年{start_date[4:6]}月{start_date[6:8]}日 - {end_date[:4]}年{end_date[4:6]}月{end_date[6:8]}日"
        self.data_dir = f"./spring_festival_{year}_data"
    
    @classmethod
    def create_2025_config(cls):
        """创建2025年春节配置"""
        return cls(
            year=2025,
            start_date='20250129',
            end_date='20250227',
            description='2025年1月29日 - 2025年2月27日'
        )
    
    @classmethod
    def create_custom_config(cls, year: int, start_date: str, end_date: str, description: str = None):
        """创建自定义配置"""
        return cls(year, start_date, end_date, description)


class MigrationDataProcessor:
    """迁移数据处理器"""
    
    # 省份排列顺序（固定不变）
    PROVINCE_ORDER = [
        "北京市", "天津市", "河北省", "山西省", "内蒙古自治区",
        "辽宁省", "吉林省", "黑龙江省", "上海市", "江苏省",
        "浙江省", "安徽省", "福建省", "江西省", "山东省",
        "河南省", "湖北省", "湖南省", "广东省", "广西壮族自治区",
        "海南省", "重庆市", "四川省", "贵州省", "云南省",
        "西藏自治区", "陕西省", "甘肃省", "青海省", "宁夏回族自治区",
        "新疆维吾尔自治区"
    ]
    
    def __init__(self, data_dir: str):
        """
        初始化处理器
        
        Args:
            data_dir: 数据目录
        """
        self.data_dir = data_dir
        self.migration_indices = {}
        os.makedirs(data_dir, exist_ok=True)
    
    def generate_date_list(self, start_date: str, end_date: str) -> List[str]:
        """生成日期列表"""
        start_dt = datetime.strptime(start_date, '%Y%m%d')
        end_dt = datetime.strptime(end_date, '%Y%m%d')
        
        date_list = []
        current_date = start_dt
        while current_date <= end_dt:
            date_list.append(current_date.strftime('%Y%m%d'))
            current_date += timedelta(days=1)
        
        return date_list
    
    def calculate_absolute_flows(self, flow_matrix: pd.DataFrame, date: str) -> pd.DataFrame:
        """
        计算绝对流量矩阵
        
        公式：绝对流量 = 流向比例 × 迁出规模指数
        
        Args:
            flow_matrix: 流向比例矩阵 (行=迁出地, 列=目的地)
            date: 日期
            
        Returns:
            绝对流量矩阵
        """
        absolute_matrix = flow_matrix.copy()
        
        for origin_province in flow_matrix.index:
            # 获取该省份在该日期的迁出规模指数
            move_out_index = self._get_migration_index(origin_province, 'move_out', date)
            
            if move_out_index > 0:
                # 计算绝对流量：比例 × 迁出指数 / 100
                for dest_province in flow_matrix.columns:
                    flow_percentage = flow_matrix.loc[origin_province, dest_province]
                    absolute_flow = (flow_percentage / 100.0) * move_out_index
                    absolute_matrix.loc[origin_province, dest_province] = absolute_flow
            else:
                # 没有迁出指数数据，设为0
                absolute_matrix.loc[origin_province, :] = 0.0
        
        return absolute_matrix
    
    def _get_migration_index(self, province: str, move_type: str, date: str) -> float:
        """获取指定省份、类型、日期的迁移规模指数"""
        if (province in self.migration_indices and 
            move_type in self.migration_indices[province] and
            'list' in self.migration_indices[province][move_type]):
            return self.migration_indices[province][move_type]['list'].get(date, 0.0)
        return 0.0


class SpringFestivalCrawler:
    """春节期间数据爬取器 - 主控制器"""
    
    def __init__(self, config: SpringFestivalConfig):
        """
        初始化爬虫
        
        Args:
            config: 配置对象
        """
        self.config = config
        self.crawler = BaiduMigrationCrawler(data_dir=config.data_dir)
        self.analyzer = MigrationDataAnalyzer(data_dir=config.data_dir)
        self.processor = MigrationDataProcessor(config.data_dir)
    
    def run_full_pipeline(self) -> bool:
        """
        运行完整的数据处理管道
        
        Returns:
            是否成功完成
        """
        try:
            self._print_header()
            
            # 步骤1：爬取数据
            if not self._crawl_data():
                return False
            
            # 步骤2：创建矩阵
            daily_matrices = self._create_matrices()
            if not daily_matrices:
                return False
            
            # 步骤3：保存结果
            self._save_results(daily_matrices)
            
            # 步骤4：显示预览和总结
            self._show_preview(daily_matrices)
            self._print_summary()
            
            return True
            
        except Exception as e:
            print(f"\n程序执行过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _print_header(self):
        """打印程序头部信息"""
        print("=" * 70)
        print(f"{self.config.year}年春节期间省际人口迁移数据爬取程序")
        print("=" * 70)
        print(f"数据时间范围: {self.config.description}")
        print(f"数据保存目录: {self.config.data_dir}")
        print(f"输出格式: 横轴为迁出地，纵轴为目的地的绝对流量CSV矩阵")
        print("=" * 70)
    
    def _crawl_data(self) -> bool:
        """爬取基础数据"""
        print("\n📥 第一阶段：数据爬取")
        print("-" * 50)
        
        # 爬取迁移规模指数
        self._crawl_migration_indices()
        
        # 爬取每日流向数据
        success_count, failed_dates = self._crawl_daily_flows()
        
        if success_count == 0:
            print("❌ 错误：没有成功爬取任何数据，程序终止。")
            return False
        
        self.failed_dates = failed_dates
        return True
    
    def _crawl_migration_indices(self):
        """爬取迁移规模指数"""
        print("\n🔍 获取迁移规模指数...")
        print("📝 说明：这是计算绝对流量的基础数据")
        
        for province_code in self.crawler.provinces.get_all_codes():
            province_name = self.crawler.provinces.code_to_name(province_code)
            self.processor.migration_indices[province_name] = {}
            
            print(f"   处理省份: {province_name}")
            
            # 获取迁出和迁入指数
            for move_type in ['move_out', 'move_in']:
                data = self._get_migration_index(province_code, move_type)
                if data:
                    self.processor.migration_indices[province_name][move_type] = data
                    print(f"     ✅ {move_type} 指数获取成功")
                else:
                    print(f"     ❌ {move_type} 指数获取失败")
            
            # 保存原始指数数据
            self._save_migration_indices(province_name)
            time.sleep(0.5)  # 避免请求过快
        
        print("✅ 迁移规模指数获取完成！")
    
    def _get_migration_index(self, province_code: str, move_type: str) -> dict:
        """获取单个省份的迁移规模指数"""
        try:
            timestamp = self.crawler.get_timestamp()
            url = f"{self.crawler.base_url}/historycurve.jsonp"
            params = {
                'dt': 'province',
                'id': province_code,
                'type': move_type,
                'callback': f'jsonp_{timestamp}'
            }
            
            import requests
            import re
            
            response = requests.get(url, params=params)
            json_match = re.search(r'{.*}', response.text)
            
            if json_match:
                json_data = json.loads(json_match.group())
                if json_data.get('errmsg') == 'SUCCESS':
                    return json_data['data']
            
            return {}
        except Exception as e:
            print(f"        ⚠️  获取迁移指数出错: {e}")
            return {}
    
    def _save_migration_indices(self, province_name: str):
        """保存迁移规模指数到文件"""
        filename = f"{province_name}_migration_indices.json"
        filepath = os.path.join(self.config.data_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.processor.migration_indices[province_name], f, 
                     ensure_ascii=False, indent=2)
    
    def _crawl_daily_flows(self) -> Tuple[int, List[str]]:
        """爬取每日流向数据"""
        print(f"\n🌊 爬取每日流向数据...")
        
        date_list = self.processor.generate_date_list(
            self.config.start_date, self.config.end_date
        )
        total_days = len(date_list)
        
        print(f"📅 共需爬取 {total_days} 天的流向数据")
        print(f"⏱️  预计需要时间: {total_days * 31 * 0.5 / 60:.1f} 分钟")
        
        success_count = 0
        failed_dates = []
        
        for i, date in enumerate(date_list, 1):
            print(f"\n   [{i:2d}/{total_days}] 正在爬取: {date}")
            
            try:
                all_data = self.crawler.crawl_all_provinces(date, move_types=['move_out'])
                if all_data:
                    success_count += 1
                    print(f"     ✅ 日期 {date} 爬取成功")
                else:
                    failed_dates.append(date)
                    print(f"     ❌ 日期 {date} 爬取失败")
            except Exception as e:
                failed_dates.append(date)
                print(f"     ❌ 日期 {date} 爬取出错: {e}")
        
        print(f"\n📊 流向数据爬取完成！成功: {success_count}/{total_days} 天")
        if failed_dates:
            print(f"⚠️  失败的日期: {', '.join(failed_dates)}")
        
        return success_count, failed_dates
    
    def _create_matrices(self) -> Dict[str, pd.DataFrame]:
        """创建每日绝对流量矩阵"""
        print(f"\n🧮 第二阶段：创建绝对流量矩阵")
        print("-" * 50)
        print("📝 计算公式：绝对流量 = 流向比例 × 迁出规模指数")
        
        date_list = self.processor.generate_date_list(
            self.config.start_date, self.config.end_date
        )
        daily_matrices = {}
        
        for date in date_list:
            try:
                # 加载流向比例矩阵
                flow_matrix = self.analyzer.create_od_matrix(date, 'move_out')
                
                # 重新排序以匹配省份顺序
                flow_matrix = flow_matrix.reindex(
                    index=MigrationDataProcessor.PROVINCE_ORDER, 
                    columns=MigrationDataProcessor.PROVINCE_ORDER, 
                    fill_value=0.0
                )
                
                # 计算绝对流量矩阵
                absolute_matrix = self.processor.calculate_absolute_flows(flow_matrix, date)
                daily_matrices[date] = absolute_matrix
                
                print(f"   ✅ 已创建日期 {date} 的绝对流量矩阵")
                
            except Exception as e:
                print(f"   ❌ 创建日期 {date} 矩阵时出错: {e}")
        
        print(f"\n🎯 矩阵创建完成！成功创建 {len(daily_matrices)} 个日期的矩阵")
        return daily_matrices
    
    def _save_results(self, daily_matrices: Dict[str, pd.DataFrame]):
        """保存结果到文件"""
        print(f"\n💾 第三阶段：保存结果文件")
        print("-" * 50)
        
        # 创建输出目录
        output_dir = os.path.join(self.config.data_dir, "daily_matrices")
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存每日CSV文件
        self._save_daily_csv(daily_matrices, output_dir)
        
        # 保存Excel汇总文件
        self._save_excel_summary(daily_matrices)
        
        # 保存信息文件
        self._save_info_file(daily_matrices)
        
        print("💾 文件保存完成！")
    
    def _save_daily_csv(self, daily_matrices: Dict[str, pd.DataFrame], output_dir: str):
        """保存每日CSV文件"""
        saved_count = 0
        
        for date, matrix in daily_matrices.items():
            try:
                # 转置矩阵：确保横轴为迁出地，纵轴为目的地
                transposed_matrix = matrix.T
                
                csv_filename = f"absolute_migration_matrix_{date}.csv"
                csv_path = os.path.join(output_dir, csv_filename)
                transposed_matrix.to_csv(csv_path, encoding='utf-8-sig')
                saved_count += 1
                
            except Exception as e:
                print(f"   ❌ 保存日期 {date} 时出错: {e}")
        
        print(f"   📄 已保存 {saved_count} 个CSV文件到 daily_matrices/ 目录")
    
    def _save_excel_summary(self, daily_matrices: Dict[str, pd.DataFrame]):
        """保存Excel汇总文件"""
        excel_path = os.path.join(
            self.config.data_dir, 
            f"spring_festival_absolute_migration_{self.config.start_date}_{self.config.end_date}.xlsx"
        )
        
        try:
            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                # 保存每日数据
                for date, matrix in daily_matrices.items():
                    transposed_matrix = matrix.T
                    sheet_name = f"Day_{date}"
                    transposed_matrix.to_excel(writer, sheet_name=sheet_name)
                
                # 添加说明sheet
                info_df = self._create_info_dataframe(daily_matrices)
                info_df.to_excel(writer, sheet_name='说明', index=False)
            
            print(f"   📊 Excel汇总文件已保存: {os.path.basename(excel_path)}")
            
        except Exception as e:
            print(f"   ❌ 保存Excel文件时出错: {e}")
    
    def _save_info_file(self, daily_matrices: Dict[str, pd.DataFrame]):
        """保存信息文件"""
        info_path = os.path.join(
            self.config.data_dir, 
            f"spring_festival_absolute_migration_{self.config.start_date}_{self.config.end_date}_info.txt"
        )
        
        with open(info_path, 'w', encoding='utf-8') as f:
            f.write(f"{self.config.year}年春节期间省际人口迁移数据（绝对流量版本）\n")
            f.write("=" * 60 + "\n")
            f.write(f"数据时间范围: {self.config.start_date} - {self.config.end_date}\n")
            f.write(f"成功处理的天数: {len(daily_matrices)}\n")
            f.write(f"矩阵大小: 31 × 31\n")
            f.write(f"数据说明: 横轴为迁出地，纵轴为目的地\n")
            f.write(f"数值含义: 绝对迁移流量指数 (非相对百分比)\n\n")
            
            f.write("计算方法:\n")
            f.write("绝对流量 = 流向比例 × 迁出规模指数\n")
            f.write("其中：\n")
            f.write("- 流向比例: provincerank接口获取的目的地分布比例\n")
            f.write("- 迁出规模指数: historycurve接口获取的迁出总强度\n\n")
            
            f.write("省份排列顺序:\n")
            for i, province in enumerate(MigrationDataProcessor.PROVINCE_ORDER, 1):
                f.write(f"{i:2d}. {province}\n")
            
            f.write(f"\n文件说明:\n")
            f.write(f"- daily_matrices/ 目录包含每日的绝对流量CSV文件\n")
            f.write(f"- spring_festival_absolute_migration_{self.config.start_date}_{self.config.end_date}.xlsx 包含所有日期的数据\n")
            f.write(f"- 每个CSV文件命名格式: absolute_migration_matrix_YYYYMMDD.csv\n")
            f.write(f"- *_migration_indices.json 包含各省份的迁移规模指数原始数据\n")
            
            f.write(f"\n可用的日期:\n")
            for date in sorted(daily_matrices.keys()):
                f.write(f"- {date}\n")
        
        print(f"   📝 信息文件已保存: {os.path.basename(info_path)}")
    
    def _create_info_dataframe(self, daily_matrices: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """创建Excel说明sheet的信息DataFrame"""
        info_data = [
            ["项目", "值"],
            ["数据时间范围", f"{self.config.start_date} - {self.config.end_date}"],
            ["成功处理的天数", str(len(daily_matrices))],
            ["矩阵大小", "31 × 31"],
            ["数据说明", "横轴为迁出地，纵轴为目的地"],
            ["数值含义", "绝对迁移流量指数"],
            ["", ""],
            ["省份排列顺序", ""],
        ]
        
        for i, province in enumerate(MigrationDataProcessor.PROVINCE_ORDER, 1):
            info_data.append([f"{i:2d}. {province}", ""])
        
        info_data.append(["", ""])
        info_data.append(["可用的日期", ""])
        for date in sorted(daily_matrices.keys()):
            info_data.append([date, ""])
        
        return pd.DataFrame(info_data)
    
    def _show_preview(self, daily_matrices: Dict[str, pd.DataFrame]):
        """显示数据预览"""
        if not daily_matrices:
            print("❌ 没有可用的矩阵数据")
            return
        
        latest_date = max(daily_matrices.keys())
        od_matrix = daily_matrices[latest_date]
        transposed_matrix = od_matrix.T  # 转置以匹配CSV格式
        
        print(f"\n👁️  数据预览 (日期: {latest_date})")
        print("-" * 50)
        print("📋 矩阵格式：横轴为迁出地，纵轴为目的地")
        print("\n前5×5矩阵:")
        print(transposed_matrix.iloc[:5, :5].round(4))
        
        # 显示主要迁移流量
        print(f"\n🔥 {latest_date} 主要迁移流量 (Top 5):")
        matrix_copy = transposed_matrix.copy()
        np.fill_diagonal(matrix_copy.values, 0)  # 排除对角线
        
        flows = []
        for dest in matrix_copy.index:
            for origin in matrix_copy.columns:
                if matrix_copy.loc[dest, origin] > 0:
                    flows.append((origin, dest, matrix_copy.loc[dest, origin]))
        
        flows.sort(key=lambda x: x[2], reverse=True)
        
        for i, (origin, dest, flow) in enumerate(flows[:5], 1):
            print(f"   {i}. {origin} → {dest}: {flow:.4f}")
    
    def _print_summary(self):
        """打印执行总结"""
        print(f"\n🎉 程序执行完成！")
        print("=" * 70)
        print(f"📂 数据保存目录: {self.config.data_dir}")
        print("\n📋 主要输出文件:")
        print("   📄 daily_matrices/ 目录：包含每日的CSV文件")
        print("      格式：absolute_migration_matrix_YYYYMMDD.csv")
        print(f"   📊 spring_festival_absolute_migration_{self.config.start_date}_{self.config.end_date}.xlsx")
        print(f"   📝 spring_festival_absolute_migration_{self.config.start_date}_{self.config.end_date}_info.txt")
        
        if hasattr(self, 'failed_dates') and self.failed_dates:
            print(f"\n⚠️  注意：有 {len(self.failed_dates)} 天的数据获取失败")
            print(f"   失败日期: {', '.join(self.failed_dates)}")
            print("   这可能是由于网络问题或API限制导致的")
        
        print("=" * 70)


def main():
    """主函数 - 程序入口点"""
    
    # ===========================================
    # 📋 配置设置区域
    # ===========================================
    # 在这里修改年份和日期范围设置
    
    # 当前配置：2025年春节
    # config = SpringFestivalConfig.create_2025_config()

    # config = SpringFestivalConfig.create_custom_config(
    #     year=2025,
    #     start_date='20250129',
    #     end_date='20250227',
    #     description='2025年1月29日 - 2025年2月27日'
    # )
    
    # # 2024年春节
    # config = SpringFestivalConfig.create_custom_config(
    #     year=2024,
    #     start_date='20240210',
    #     end_date='20240310',
    #     description='2024年2月10日 - 2024年3月10日'
    # )
    
    # # 2023年春节
    # config = SpringFestivalConfig.create_custom_config(
    #     year=2023,
    #     start_date='20230122',
    #     end_date='20230220',
    #     description='2023年1月22日 - 2023年2月20日'
    # )

    # # 2019年春节
    config = SpringFestivalConfig.create_custom_config(
        year=2019,
        start_date='20190205',
        end_date='20190306',
        description='2019年2月5日 - 2019年3月6日'
    )

    
    # # 自定义时间段（如元旦假期）
    # config = SpringFestivalConfig.create_custom_config(
    #     year=2025,
    #     start_date='20250101',
    #     end_date='20250107',
    #     description='2025年1月1日 - 2025年1月7日（元旦假期）'
    # )
    # config.data_dir = f"./custom_period_{config.year}_data"
    
    # ===========================================
    # 🚀 执行数据处理管道
    # ===========================================
    
    crawler = SpringFestivalCrawler(config)
    success = crawler.run_full_pipeline()
    
    if not success:
        print("❌ 程序执行失败，请检查网络连接和数据目录权限")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())