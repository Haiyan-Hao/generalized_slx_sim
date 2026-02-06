#!/usr/bin/env python3
"""
Distribution Analysis Script for Modeling Variables

This script analyzes the distribution of GDP, population, and distance data
to determine if they follow normal or log-normal distributions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import normaltest, shapiro, jarque_bera
import warnings
warnings.filterwarnings('ignore')

# Set Chinese font for matplotlib
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees)
    
    Parameters:
    lat1, lon1: latitude and longitude of first point
    lat2, lon2: latitude and longitude of second point
    
    Returns:
    distance in kilometers
    """
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    
    # Radius of earth in kilometers
    r = 6371
    return c * r

def load_and_process_data():
    """Load and process the data files using methods from auxiliary_data_processor.py"""
    print("Loading data files...")
    
    def _standardize_province_names(df):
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
    
    def _clean_data_columns(df):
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
    
    def _filter_valid_provinces(df):
        """过滤出有效的省份数据，移除注释行"""
        # 基于第一列是否为有效省份名称进行过滤
        valid_provinces = [
            '北京', '天津', '河北', '山西', '内蒙古', '辽宁', '吉林', '黑龙江',
            '上海', '江苏', '浙江', '安徽', '福建', '江西', '山东', '河南',
            '湖北', '湖南', '广东', '广西', '海南', '重庆', '四川', '贵州',
            '云南', '西藏', '陕西', '甘肃', '青海', '宁夏', '新疆'
        ]
        
        # 标准化省份名称
        df = _standardize_province_names(df)
        
        # 过滤有效省份
        mask = df.iloc[:, 0].isin(valid_provinces)
        filtered_df = df[mask].copy()
        
        return filtered_df
    
    # Load GDP data with multiple encoding attempts
    gdp_path = 'data/gdp.csv'
    gdp_df = None
    for encoding in ['gbk', 'gb2312', 'utf-8']:
        try:
            gdp_df = pd.read_csv(gdp_path, encoding=encoding, skiprows=3)
            print(f"✓ GDP数据加载完成: {gdp_df.shape} (编码: {encoding})")
            break
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    
    if gdp_df is None:
        raise UnicodeDecodeError("无法解码GDP数据文件")
    
    # Load population data with multiple encoding attempts
    pop_path = 'data/pop.csv'
    pop_df = None
    for encoding in ['gbk', 'gb2312', 'utf-8']:
        try:
            pop_df = pd.read_csv(pop_path, encoding=encoding, skiprows=3)
            print(f"✓ 人口数据加载完成: {pop_df.shape} (编码: {encoding})")
            break
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    
    if pop_df is None:
        raise UnicodeDecodeError("无法解码人口数据文件")
    
    # Load location data with multiple encoding attempts
    location_path = 'data/location.csv'
    location_df = None
    for encoding in ['utf-8', 'gbk', 'gb2312']:
        try:
            location_df = pd.read_csv(location_path, encoding=encoding)
            print(f"✓ 位置数据加载完成: {location_df.shape} (编码: {encoding})")
            break
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    
    if location_df is None:
        raise UnicodeDecodeError("无法解码位置数据文件")
    
    # Clean and process data
    gdp_clean = _clean_data_columns(gdp_df)
    pop_clean = _clean_data_columns(pop_df)
    
    # Filter valid provinces
    gdp_filtered = _filter_valid_provinces(gdp_clean)
    pop_filtered = _filter_valid_provinces(pop_clean)
    
    # Standardize location data
    location_clean = _standardize_province_names(location_df)
    location_clean.columns = ['region', 'longitude', 'latitude']
    location_clean['longitude'] = location_clean['longitude'].astype(float)
    location_clean['latitude'] = location_clean['latitude'].astype(float)
    
    # Extract standardized province names
    standard_province_names = location_clean['region'].tolist()
    
    # Set index and reorder data
    gdp_ordered = gdp_filtered.set_index(gdp_filtered.columns[0]).reindex(standard_province_names)
    pop_ordered = pop_filtered.set_index(pop_filtered.columns[0]).reindex(standard_province_names)
    
    # Fill missing values with 0
    gdp_ordered = gdp_ordered.fillna(0)
    pop_ordered = pop_ordered.fillna(0)
    
    # Use all 3 years data for analysis
    years = [2022, 2023, 2024]
    gdp_all_years = []
    pop_all_years = []
    
    for year in years:
        if year in gdp_ordered.columns and year in pop_ordered.columns:
            gdp_all_years.extend(gdp_ordered[year].values)
            pop_all_years.extend(pop_ordered[year].values)
        else:
            print(f"Warning: Year {year} data not available")
    
    # Create DataFrames for merging (using 2024 as reference for region names)
    gdp_2024_df = pd.DataFrame({
        'region': standard_province_names,
        '2024': gdp_ordered[2024].values
    })
    pop_2024_df = pd.DataFrame({
        'region': standard_province_names,
        '2024': pop_ordered[2024].values
    })
    
    return gdp_2024_df, pop_2024_df, location_clean, np.array(gdp_all_years), np.array(pop_all_years)

def calculate_distance_matrix(location_df):
    """Calculate distance matrix between all regions"""
    print("Calculating distance matrix...")
    
    n_regions = len(location_df)
    distance_matrix = np.zeros((n_regions, n_regions))
    
    for i in range(n_regions):
        for j in range(n_regions):
            if i != j:
                lat1, lon1 = location_df.iloc[i]['latitude'], location_df.iloc[i]['longitude']
                lat2, lon2 = location_df.iloc[j]['latitude'], location_df.iloc[j]['longitude']
                distance_matrix[i, j] = haversine_distance(lat1, lon1, lat2, lon2)
    
    # Get upper triangular distances (excluding diagonal)
    distances = []
    for i in range(n_regions):
        for j in range(i+1, n_regions):
            distances.append(distance_matrix[i, j])
    
    return np.array(distances)

def test_distribution(data, name, alpha=0.05):
    """
    Test if data follows normal or log-normal distribution
    
    Parameters:
    data: array-like, the data to test
    name: string, name of the variable
    alpha: float, significance level
    
    Returns:
    dict with test results
    """
    print(f"\n=== Testing {name} Distribution ===")
    
    # Remove any NaN or infinite values
    data_clean = data[~np.isnan(data) & ~np.isinf(data)]
    
    if len(data_clean) == 0:
        print(f"No valid data for {name}")
        return None
    
    results = {
        'variable': name,
        'n_observations': len(data_clean),
        'mean': np.mean(data_clean),
        'std': np.std(data_clean),
        'skewness': stats.skew(data_clean),
        'kurtosis': stats.kurtosis(data_clean)
    }
    
    # Test for normal distribution
    print(f"Testing normal distribution for {name}:")
    
    # Shapiro-Wilk test (good for small samples)
    if len(data_clean) <= 5000:
        shapiro_stat, shapiro_p = shapiro(data_clean)
        results['shapiro_stat'] = shapiro_stat
        results['shapiro_p'] = shapiro_p
        print(f"  Shapiro-Wilk test: statistic={shapiro_stat:.4f}, p-value={shapiro_p:.4f}")
        if shapiro_p > alpha:
            print(f"  → Normal distribution (p > {alpha})")
        else:
            print(f"  → Not normal distribution (p ≤ {alpha})")
    
    # D'Agostino and Pearson's test
    dagostino_stat, dagostino_p = normaltest(data_clean)
    results['dagostino_stat'] = dagostino_stat
    results['dagostino_p'] = dagostino_p
    print(f"  D'Agostino-Pearson test: statistic={dagostino_stat:.4f}, p-value={dagostino_p:.4f}")
    if dagostino_p > alpha:
        print(f"  → Normal distribution (p > {alpha})")
    else:
        print(f"  → Not normal distribution (p ≤ {alpha})")
    
    # Jarque-Bera test
    jb_stat, jb_p = jarque_bera(data_clean)
    results['jb_stat'] = jb_stat
    results['jb_p'] = jb_p
    print(f"  Jarque-Bera test: statistic={jb_stat:.4f}, p-value={jb_p:.4f}")
    if jb_p > alpha:
        print(f"  → Normal distribution (p > {alpha})")
    else:
        print(f"  → Not normal distribution (p ≤ {alpha})")
    
    # Test for log-normal distribution
    print(f"\nTesting log-normal distribution for {name}:")
    
    # Check if all values are positive
    if np.all(data_clean > 0):
        log_data = np.log(data_clean)
        
        # Test if log-transformed data is normal
        if len(log_data) <= 5000:
            shapiro_log_stat, shapiro_log_p = shapiro(log_data)
            results['shapiro_log_stat'] = shapiro_log_stat
            results['shapiro_log_p'] = shapiro_log_p
            print(f"  Shapiro-Wilk test (log-transformed): statistic={shapiro_log_stat:.4f}, p-value={shapiro_log_p:.4f}")
            if shapiro_log_p > alpha:
                print(f"  → Log-normal distribution (p > {alpha})")
            else:
                print(f"  → Not log-normal distribution (p ≤ {alpha})")
        
        dagostino_log_stat, dagostino_log_p = normaltest(log_data)
        results['dagostino_log_stat'] = dagostino_log_stat
        results['dagostino_log_p'] = dagostino_log_p
        print(f"  D'Agostino-Pearson test (log-transformed): statistic={dagostino_log_stat:.4f}, p-value={dagostino_log_p:.4f}")
        if dagostino_log_p > alpha:
            print(f"  → Log-normal distribution (p > {alpha})")
        else:
            print(f"  → Not log-normal distribution (p ≤ {alpha})")
        
        jb_log_stat, jb_log_p = jarque_bera(log_data)
        results['jb_log_stat'] = jb_log_stat
        results['jb_log_p'] = jb_log_p
        print(f"  Jarque-Bera test (log-transformed): statistic={jb_log_stat:.4f}, p-value={jb_log_p:.4f}")
        if jb_log_p > alpha:
            print(f"  → Log-normal distribution (p > {alpha})")
        else:
            print(f"  → Not log-normal distribution (p ≤ {alpha})")
    else:
        print(f"  Cannot test log-normal: {name} contains non-positive values")
        results['log_normal_testable'] = False
    
    return results

def plot_distributions(gdp_data, pop_data, distance_data):
    """Create distribution plots"""
    print("\nCreating distribution plots...")
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle('Distribution Analysis of Modeling Variables', fontsize=16)
    
    # GDP plots
    axes[0, 0].hist(gdp_data, bins=20, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 0].set_title('GDP Distribution (Original)')
    axes[0, 0].set_xlabel('GDP (亿元)')
    axes[0, 0].set_ylabel('Frequency')
    
    axes[0, 1].hist(np.log(gdp_data), bins=20, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 1].set_title('GDP Distribution (Log-transformed)')
    axes[0, 1].set_xlabel('Log(GDP)')
    axes[0, 1].set_ylabel('Frequency')
    
    stats.probplot(gdp_data, dist="norm", plot=axes[0, 2])
    axes[0, 2].set_title('GDP Q-Q Plot (Normal)')
    
    # Population plots
    axes[1, 0].hist(pop_data, bins=20, alpha=0.7, color='green', edgecolor='black')
    axes[1, 0].set_title('Population Distribution (Original)')
    axes[1, 0].set_xlabel('Population (万人)')
    axes[1, 0].set_ylabel('Frequency')
    
    axes[1, 1].hist(np.log(pop_data), bins=20, alpha=0.7, color='green', edgecolor='black')
    axes[1, 1].set_title('Population Distribution (Log-transformed)')
    axes[1, 1].set_xlabel('Log(Population)')
    axes[1, 1].set_ylabel('Frequency')
    
    stats.probplot(pop_data, dist="norm", plot=axes[1, 2])
    axes[1, 2].set_title('Population Q-Q Plot (Normal)')
    
    # Distance plots
    axes[2, 0].hist(distance_data, bins=20, alpha=0.7, color='red', edgecolor='black')
    axes[2, 0].set_title('Distance Distribution (Original)')
    axes[2, 0].set_xlabel('Distance (km)')
    axes[2, 0].set_ylabel('Frequency')
    
    axes[2, 1].hist(np.log(distance_data), bins=20, alpha=0.7, color='red', edgecolor='black')
    axes[2, 1].set_title('Distance Distribution (Log-transformed)')
    axes[2, 1].set_xlabel('Log(Distance)')
    axes[2, 1].set_ylabel('Frequency')
    
    stats.probplot(distance_data, dist="norm", plot=axes[2, 2])
    axes[2, 2].set_title('Distance Q-Q Plot (Normal)')
    
    plt.tight_layout()
    plt.savefig('distribution_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function to run the distribution analysis"""
    print("=== Distribution Analysis for Modeling Variables (3 Years Data) ===\n")
    
    # Load and process data
    gdp_2024, pop_2024, location_df, gdp_all_years, pop_all_years = load_and_process_data()
    
    # Extract data for analysis
    gdp_data = gdp_all_years  # Use all 3 years data
    pop_data = pop_all_years  # Use all 3 years data
    
    # Calculate distances
    distance_data = calculate_distance_matrix(location_df)
    
    print(f"Data summary:")
    print(f"  GDP: {len(gdp_data)} observations (3 years × 31 provinces)")
    print(f"  Population: {len(pop_data)} observations (3 years × 31 provinces)")
    print(f"  Distances: {len(distance_data)} observations (31×30/2 pairs)")
    
    # Test distributions
    gdp_results = test_distribution(gdp_data, "GDP (3 Years)")
    pop_results = test_distribution(pop_data, "Population (3 Years)")
    distance_results = test_distribution(distance_data, "Distance")
    
    # Create plots
    plot_distributions(gdp_data, pop_data, distance_data)
    
    # Summary
    print("\n=== SUMMARY ===")
    print("Based on statistical tests (α = 0.05):")
    
    for results in [gdp_results, pop_results, distance_results]:
        if results is None:
            continue
            
        var_name = results['variable']
        print(f"\n{var_name}:")
        
        # Check normal distribution
        normal_tests = []
        if 'shapiro_p' in results:
            normal_tests.append(results['shapiro_p'] > 0.05)
        if 'dagostino_p' in results:
            normal_tests.append(results['dagostino_p'] > 0.05)
        if 'jb_p' in results:
            normal_tests.append(results['jb_p'] > 0.05)
        
        normal_support = sum(normal_tests) / len(normal_tests) if normal_tests else 0
        
        # Check log-normal distribution
        log_normal_tests = []
        if 'shapiro_log_p' in results:
            log_normal_tests.append(results['shapiro_log_p'] > 0.05)
        if 'dagostino_log_p' in results:
            log_normal_tests.append(results['dagostino_log_p'] > 0.05)
        if 'jb_log_p' in results:
            log_normal_tests.append(results['jb_log_p'] > 0.05)
        
        log_normal_support = sum(log_normal_tests) / len(log_normal_tests) if log_normal_tests else 0
        
        print(f"  Normal distribution support: {normal_support:.1%}")
        print(f"  Log-normal distribution support: {log_normal_support:.1%}")
        
        if log_normal_support > normal_support:
            print(f"  → Recommended: Log-normal distribution")
        elif normal_support > 0.5:
            print(f"  → Recommended: Normal distribution")
        else:
            print(f"  → Neither normal nor log-normal clearly supported")
    
    print(f"\nPlots saved as 'distribution_analysis.png'")

if __name__ == "__main__":
    main()
