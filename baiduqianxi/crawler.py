#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced Baidu Migration Data Crawler
用于获取全国任意两个省份之间的迁移流量数据
"""

import requests
import json
import re
import time
import os
from datetime import datetime, timedelta
import pandas as pd
from typing import Dict, List, Optional, Tuple
import numpy as np


class ChinaProvinces:
    """中国省份代码映射表"""
    
    # 全国省份代码映射 (百度迁徙使用的行政区划代码)
    PROVINCE_CODES = {
        # 直辖市
        '110000': '北京市',
        '120000': '天津市', 
        '310000': '上海市',
        '500000': '重庆市',
        
        # 省份
        '130000': '河北省',
        '140000': '山西省',
        '150000': '内蒙古自治区',
        '210000': '辽宁省',
        '220000': '吉林省',
        '230000': '黑龙江省',
        '320000': '江苏省',
        '330000': '浙江省',
        '340000': '安徽省',
        '350000': '福建省',
        '360000': '江西省',
        '370000': '山东省',
        '410000': '河南省',
        '420000': '湖北省',
        '430000': '湖南省',
        '440000': '广东省',
        '450000': '广西壮族自治区',
        '460000': '海南省',
        '510000': '四川省',
        '520000': '贵州省',
        '530000': '云南省',
        '540000': '西藏自治区',
        '610000': '陕西省',
        '620000': '甘肃省',
        '630000': '青海省',
        '640000': '宁夏回族自治区',
        '650000': '新疆维吾尔自治区',
        # 特别行政区 (百度迁徙可能不包含)
        # '710000': '台湾省',
        # '810000': '香港特别行政区',
        # '820000': '澳门特别行政区'
    }
    
    @classmethod
    def get_all_codes(cls) -> List[str]:
        """获取所有省份代码"""
        return list(cls.PROVINCE_CODES.keys())
    
    @classmethod
    def get_all_names(cls) -> List[str]:
        """获取所有省份名称"""
        return list(cls.PROVINCE_CODES.values())
    
    @classmethod
    def code_to_name(cls, code: str) -> str:
        """代码转名称"""
        return cls.PROVINCE_CODES.get(code, f"未知省份({code})")
    
    @classmethod
    def name_to_code(cls, name: str) -> Optional[str]:
        """名称转代码"""
        for code, province_name in cls.PROVINCE_CODES.items():
            if province_name == name:
                return code
        return None


class BaiduMigrationCrawler:
    """百度迁徙数据爬虫"""
    
    def __init__(self, data_dir: str = "./migration_data"):
        """
        初始化爬虫
        
        Args:
            data_dir: 数据保存目录
        """
        self.data_dir = data_dir
        self.base_url = "http://huiyan.baidu.com/migration"
        self.provinces = ChinaProvinces()
        
        # 确保数据目录存在
        os.makedirs(self.data_dir, exist_ok=True)
        
    def get_timestamp(self) -> str:
        """获取当前时间戳"""
        return str(int(time.time() * 1000))
    
    def get_last_date(self) -> Optional[str]:
        """获取API最新可用日期"""
        try:
            url = f'{self.base_url}/lastdate.jsonp'
            response = requests.get(url)
            json_match = re.search(r'{.*}', response.text)
            
            if json_match:
                json_data = json.loads(json_match.group())
                last_date = json_data['data']['lastdate']
                print(f"API最新可用日期: {last_date}")
                return last_date
            else:
                print("获取最新日期失败")
                return None
                
        except Exception as e:
            print(f"获取最新日期时出错: {e}")
            return None
    
    def get_province_migration_data(self, province_code: str, move_type: str, date: str) -> Optional[Dict]:
        """
        获取某个省份的迁移数据
        
        Args:
            province_code: 省份代码 (6位数字字符串)
            move_type: 'move_in' 或 'move_out' 
            date: 日期 (格式: YYYYMMDD)
            
        Returns:
            包含迁移数据的字典，或None如果失败
        """
        try:
            province_name = self.provinces.code_to_name(province_code)
            print(f"正在获取 {province_name} {move_type} 数据，日期: {date}")
            
            # 构建URL
            timestamp = self.get_timestamp()
            url = f"{self.base_url}/provincerank.jsonp"
            params = {
                'dt': 'province',
                'id': province_code,
                'type': move_type,
                'date': date,
                'callback': f'jsonp_{timestamp}'
            }
            
            response = requests.get(url, params=params)
            
            # 提取JSON数据
            json_match = re.search(r'{.*}', response.text)
            if json_match:
                json_data = json.loads(json_match.group())
                
                if json_data.get('errmsg') == 'SUCCESS':
                    return json_data['data']
                else:
                    print(f"API返回错误: {json_data.get('errmsg', 'Unknown error')}")
                    return None
            else:
                print("响应中未找到有效JSON数据")
                return None
                
        except Exception as e:
            print(f"获取数据时出错: {e}")
            return None
    
    def save_data(self, data: Dict, province_code: str, move_type: str, date: str):
        """保存数据到文件"""
        province_name = self.provinces.code_to_name(province_code)
        filename = f"{province_name}_{move_type}_{date}.json"
        filepath = os.path.join(self.data_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"数据已保存到: {filepath}")
    
    def crawl_all_provinces(self, date: str, move_types: List[str] = ['move_in', 'move_out']) -> Dict[str, Dict]:
        """
        爬取所有省份的迁移数据
        
        Args:
            date: 日期 (格式: YYYYMMDD)
            move_types: 迁移类型列表
            
        Returns:
            包含所有数据的字典
        """
        all_data = {}
        
        for province_code in self.provinces.get_all_codes():
            province_name = self.provinces.code_to_name(province_code)
            all_data[province_name] = {}
            
            for move_type in move_types:
                print(f"\n正在处理: {province_name} - {move_type}")
                
                data = self.get_province_migration_data(province_code, move_type, date)
                
                if data:
                    all_data[province_name][move_type] = data
                    self.save_data(data, province_code, move_type, date)
                else:
                    print(f"获取 {province_name} {move_type} 数据失败")
                
                # 添加延迟避免请求过快
                time.sleep(0.5)
        
        return all_data
    
    def crawl_date_range(self, start_date: str, end_date: str, move_types: List[str] = ['move_in', 'move_out']):
        """
        爬取日期范围内的数据
        
        Args:
            start_date: 开始日期 (格式: YYYYMMDD)
            end_date: 结束日期 (格式: YYYYMMDD)
            move_types: 迁移类型列表
        """
        # 生成日期列表
        start_dt = datetime.strptime(start_date, '%Y%m%d')
        end_dt = datetime.strptime(end_date, '%Y%m%d')
        
        current_date = start_dt
        while current_date <= end_dt:
            date_str = current_date.strftime('%Y%m%d')
            print(f"\n{'='*50}")
            print(f"开始爬取日期: {date_str}")
            print(f"{'='*50}")
            
            self.crawl_all_provinces(date_str, move_types)
            
            current_date += timedelta(days=1)
        
        print(f"\n所有数据爬取完成！数据保存在: {self.data_dir}")


class MigrationDataAnalyzer:
    """迁移数据分析器"""
    
    def __init__(self, data_dir: str = "./migration_data"):
        """
        初始化分析器
        
        Args:
            data_dir: 数据目录
        """
        self.data_dir = data_dir
        self.provinces = ChinaProvinces()
    
    def load_migration_data(self, date: str, move_types: List[str] = None) -> Dict[str, Dict]:
        """
        加载指定日期的迁移数据
        
        Args:
            date: 日期 (格式: YYYYMMDD)
            move_types: 要加载的移动类型列表，默认为['move_in', 'move_out']
            
        Returns:
            包含所有省份迁移数据的字典
        """
        if move_types is None:
            move_types = ['move_in', 'move_out']
        
        migration_data = {}
        
        for province_code in self.provinces.get_all_codes():
            province_name = self.provinces.code_to_name(province_code)
            migration_data[province_name] = {}
            
            for move_type in move_types:
                filename = f"{province_name}_{move_type}_{date}.json"
                filepath = os.path.join(self.data_dir, filename)
                
                if os.path.exists(filepath):
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        migration_data[province_name][move_type] = data
                else:
                    # 只有在实际需要该文件时才报告错误
                    if move_type in ['move_out']:  # 对于绝对流量计算，move_out是必需的
                        print(f"⚠️  重要文件不存在: {filepath}")
        
        return migration_data
    
    def create_od_matrix(self, date: str, move_type: str = 'move_out') -> pd.DataFrame:
        """
        创建Origin-Destination矩阵
        
        Args:
            date: 日期 (格式: YYYYMMDD)
            move_type: 'move_in' 或 'move_out'
            
        Returns:
            O-D矩阵 (pandas DataFrame)
        """
        # 获取所有省份名称
        all_provinces = self.provinces.get_all_names()
        
        # 初始化矩阵
        od_matrix = pd.DataFrame(0.0, index=all_provinces, columns=all_provinces)
        
        # 加载数据 - 只加载需要的移动类型
        migration_data = self.load_migration_data(date, move_types=[move_type])
        
        # 填充矩阵
        for origin_province, data in migration_data.items():
            if move_type in data and 'list' in data[move_type]:
                for dest_info in data[move_type]['list']:
                    dest_province = dest_info['province_name']
                    value = dest_info['value']
                    
                    if dest_province in all_provinces:
                        if move_type == 'move_out':
                            # 迁出数据：行为起点，列为终点
                            od_matrix.loc[origin_province, dest_province] = value
                        else:
                            # 迁入数据：列为起点，行为终点
                            od_matrix.loc[dest_province, origin_province] = value
        
        return od_matrix
    
    def get_province_pair_flow(self, origin: str, destination: str, date: str) -> Tuple[float, float]:
        """
        获取两个省份之间的双向流量
        
        Args:
            origin: 起点省份名称
            destination: 终点省份名称
            date: 日期 (格式: YYYYMMDD)
            
        Returns:
            (从origin到destination的流量, 从destination到origin的流量)
        """
        od_matrix_out = self.create_od_matrix(date, 'move_out')
        
        flow_o_to_d = od_matrix_out.loc[origin, destination] if origin in od_matrix_out.index and destination in od_matrix_out.columns else 0
        flow_d_to_o = od_matrix_out.loc[destination, origin] if destination in od_matrix_out.index and origin in od_matrix_out.columns else 0
        
        return flow_o_to_d, flow_d_to_o
    
    def save_od_matrix(self, date: str, move_type: str = 'move_out', format: str = 'csv'):
        """
        保存O-D矩阵到文件
        
        Args:
            date: 日期 (格式: YYYYMMDD)
            move_type: 'move_in' 或 'move_out'
            format: 文件格式 ('csv', 'excel', 'json')
        """
        od_matrix = self.create_od_matrix(date, move_type)
        
        if format == 'csv':
            filename = f"od_matrix_{move_type}_{date}.csv"
            filepath = os.path.join(self.data_dir, filename)
            od_matrix.to_csv(filepath, encoding='utf-8-sig')
        elif format == 'excel':
            filename = f"od_matrix_{move_type}_{date}.xlsx"
            filepath = os.path.join(self.data_dir, filename)
            od_matrix.to_excel(filepath)
        elif format == 'json':
            filename = f"od_matrix_{move_type}_{date}.json"
            filepath = os.path.join(self.data_dir, filename)
            od_matrix.to_json(filepath, orient='index', force_ascii=False, indent=2)
        
        print(f"O-D矩阵已保存到: {filepath}")


def main():
    """主函数 - 使用示例"""
    # 初始化爬虫
    crawler = BaiduMigrationCrawler(data_dir="./national_migration_data")
    
    # 获取最新可用日期
    last_date = crawler.get_last_date()
    
    if last_date:
        print(f"\n开始爬取全国省际迁移数据...")
        
        # 爬取指定日期的数据 (这里使用最新日期)
        crawler.crawl_all_provinces(last_date)
        
        # 分析数据
        analyzer = MigrationDataAnalyzer(data_dir="./national_migration_data")
        
        # 创建并保存O-D矩阵
        print(f"\n正在生成O-D矩阵...")
        analyzer.save_od_matrix(last_date, 'move_out', 'csv')
        analyzer.save_od_matrix(last_date, 'move_out', 'excel')
        
        # 示例：查询特定省份间的流量
        print(f"\n示例查询：")
        flow_out, flow_in = analyzer.get_province_pair_flow("广东省", "北京市", last_date)
        print(f"广东省 -> 北京市: {flow_out}")
        print(f"北京市 -> 广东省: {flow_in}")
        
        print(f"\n数据爬取和分析完成！")
    else:
        print("无法获取最新日期，请检查网络连接")


if __name__ == "__main__":
    main()
