"""
OD Matrix Average Calculation and Visualization Module

This module is used to calculate the average of multi-year migration OD matrices
and provides heatmap visualization functionality. Supports real flow display 
(restored through adjustment factors).
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional, Tuple
import warnings
from datetime import datetime

# Import data processing module
from spring_festival_data_processor import SpringFestivalDataProcessor


# Chinese to English province name mapping
PROVINCE_NAME_MAPPING = {
    '北京市': 'Beijing',
    '天津市': 'Tianjin',
    '河北省': 'Hebei',
    '山西省': 'Shanxi',
    '内蒙古自治区': 'Inner Mongolia',
    '辽宁省': 'Liaoning',
    '吉林省': 'Jilin',
    '黑龙江省': 'Heilongjiang',
    '上海市': 'Shanghai',
    '江苏省': 'Jiangsu',
    '浙江省': 'Zhejiang',
    '安徽省': 'Anhui',
    '福建省': 'Fujian',
    '江西省': 'Jiangxi',
    '山东省': 'Shandong',
    '河南省': 'Henan',
    '湖北省': 'Hubei',
    '湖南省': 'Hunan',
    '广东省': 'Guangdong',
    '广西壮族自治区': 'Guangxi',
    '海南省': 'Hainan',
    '重庆市': 'Chongqing',
    '四川省': 'Sichuan',
    '贵州省': 'Guizhou',
    '云南省': 'Yunnan',
    '西藏自治区': 'Tibet',
    '陕西省': 'Shaanxi',
    '甘肃省': 'Gansu',
    '青海省': 'Qinghai',
    '宁夏回族自治区': 'Ningxia',
    '新疆维吾尔自治区': 'Xinjiang'
}


def translate_province_names(chinese_names: List[str]) -> List[str]:
    """
    Translate Chinese province names to English
    
    Args:
        chinese_names: List of Chinese province names
        
    Returns:
        List of English province names
    """
    english_names = []
    for name in chinese_names:
        english_name = PROVINCE_NAME_MAPPING.get(name, name)
        english_names.append(english_name)
    return english_names


class ODMatrixAnalyzer:
    """OD Matrix Analyzer"""
    
    def __init__(self, base_data_path: str, device: str = 'cpu'):
        """
        Initialize OD Matrix Analyzer
        
        Args:
            base_data_path: Base path containing spring_festival data folders
            device: PyTorch device
        """
        self.base_data_path = base_data_path
        self.device = torch.device(device)
        self.processor = SpringFestivalDataProcessor(base_data_path, device)
        
        # Adjustment factor: used to restore real flow
        self.adjustment_factor = 0.0000324
        
        # Store calculation results
        self.yearly_matrices = {}
        self.average_matrix = None
        self.province_names = None
        self.province_names_en = None
        
    def load_yearly_od_matrices(self, years: List[int], day_start: Optional[int] = None, day_end: Optional[int] = None) -> Dict[int, torch.Tensor]:
        """
        Load OD matrix data for multiple years with optional day range selection
        
        Args:
            years: List of years
            day_start: Start day (1-indexed, inclusive), if None start from day 1
            day_end: End day (inclusive), if None end at last day
            
        Returns:
            Dict[year, OD matrix tensor]
        """
        print(f"🔄 Loading OD matrix data for {len(years)} years...")
        if day_start is not None or day_end is not None:
            print(f"   📅 Day range: {day_start or 1} to {day_end or 'last'}")
        
        yearly_matrices = {}
        
        for year in years:
            try:
                # Load annual data with day range selection
                migration_tensor, dates, province_names = self.processor.load_year_data(year, day_start, day_end)
                
                # Save province names (first time)
                if self.province_names is None:
                    self.province_names = province_names
                    self.province_names_en = translate_province_names(province_names)
                
                # Calculate annual average OD matrix
                # migration_tensor shape: (1, T, n, n)
                year_avg_matrix = migration_tensor.squeeze(0).mean(dim=0)  # (n, n)
                
                # Restore real flow (divide by adjustment factor)
                year_avg_matrix = year_avg_matrix / self.adjustment_factor
                
                yearly_matrices[year] = year_avg_matrix
                
                print(f"  ✓ {year}: {migration_tensor.shape[1]} time steps, "
                      f"average flow range [{year_avg_matrix.min():.1f}, {year_avg_matrix.max():.1f}]")
                
            except Exception as e:
                print(f"  ❌ Failed to load {year} data: {e}")
                continue
        
        self.yearly_matrices = yearly_matrices
        print(f"✓ Successfully loaded data for {len(yearly_matrices)} years")
        
        return yearly_matrices
    
    def calculate_multi_year_average(self, years: Optional[List[int]] = None) -> torch.Tensor:
        """
        Calculate multi-year average of OD matrices
        
        Args:
            years: List of years to calculate average, if None use all loaded years
            
        Returns:
            Average OD matrix tensor (n, n)
        """
        if not self.yearly_matrices:
            raise ValueError("Please load annual OD matrix data first")
        
        if years is None:
            years = list(self.yearly_matrices.keys())
        
        print(f"📊 Calculating average OD matrix for years {years}...")
        
        # Collect matrices for specified years
        matrices_to_average = []
        for year in years:
            if year in self.yearly_matrices:
                matrices_to_average.append(self.yearly_matrices[year])
            else:
                print(f"  ⚠️  Data for year {year} not loaded, skipping")
        
        if not matrices_to_average:
            raise ValueError("No available year data for calculating average")
        
        # Calculate average
        matrices_stack = torch.stack(matrices_to_average, dim=0)  # (num_years, n, n)
        self.average_matrix = matrices_stack.mean(dim=0)  # (n, n)
        
        print(f"✓ Average OD matrix calculation completed:")
        print(f"  Participating years: {years}")
        print(f"  Matrix shape: {self.average_matrix.shape}")
        print(f"  Flow range: [{self.average_matrix.min():.1f}, {self.average_matrix.max():.1f}]")
        print(f"  Total flow: {self.average_matrix.sum():.1f}")
        
        return self.average_matrix
    
    def visualize_od_matrix(self, matrix: torch.Tensor, title: str, 
                           save_path: Optional[str] = None,
                           figsize: Tuple[int, int] = (12, 10),
                           cmap: str = 'Reds') -> None:
        """
        Visualize single OD matrix

        Args:
            matrix: OD matrix tensor (n, n)
            title: Chart title
            save_path: Save path
            figsize: Figure size
            cmap: Color map
        """
        # Convert to numpy array
        if torch.is_tensor(matrix):
            matrix_np = matrix.cpu().numpy()
        else:
            matrix_np = matrix

        # Use matplotlib's subgridspec to create a space on the right for the colorbar
        fig = plt.figure(figsize=figsize)
        # 2 columns, main plot left, colorbar right
        gs = fig.add_gridspec(1, 2, width_ratios=[20, 1], wspace=0.15)

        ax = fig.add_subplot(gs[0, 0])
        cbar_ax = fig.add_subplot(gs[0, 1])

        # Create the heatmap with the separate colorbar axis
        if self.province_names_en is not None and len(self.province_names_en) <= 31:
            sns.heatmap(
                matrix_np,
                xticklabels=self.province_names_en,
                yticklabels=self.province_names_en,
                cmap=cmap,
                annot=False,
                fmt='.1f',
                cbar=True,
                cbar_ax=cbar_ax,
                cbar_kws={'orientation': 'vertical', 'label': 'Migration Flow'},
                ax=ax
            )
            ax.set_xticklabels(self.province_names_en, rotation=45, ha='right', fontsize=10)
            ax.set_yticklabels(self.province_names_en, rotation=0, fontsize=10)
        else:
            sns.heatmap(
                matrix_np,
                cmap=cmap,
                annot=False,
                fmt='.1f',
                cbar=True,
                cbar_ax=cbar_ax,
                cbar_kws={'orientation': 'vertical', 'label': 'Migration Flow'},
                ax=ax
            )

        # Title and axis labels
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('Origin Province', fontsize=12, labelpad=12)
        ax.set_ylabel('Destination Province', fontsize=12, labelpad=12)
        cbar_ax.yaxis.set_label_position('right')
        cbar_ax.yaxis.set_ticks_position('right')

        # Remove ticks and label on x-axis of colorbar axis
        cbar_ax.xaxis.set_ticks([])
        cbar_ax.xaxis.set_ticklabels([])

        plt.tight_layout(rect=(0, 0, 1, 1))
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to: {save_path}")
        plt.show()

    def visualize_yearly_comparison(self, years: Optional[List[int]] = None,
                                  save_path: Optional[str] = None,
                                  figsize: Tuple[int, int] = (22, 8)) -> None:
        """
        Visualize multi-year OD matrix comparison

        Args:
            years: List of years to compare
            save_path: Save path
            figsize: Figure size
        """
        if not self.yearly_matrices:
            raise ValueError("Please load annual OD matrix data first")

        if years is None:
            years = sorted(list(self.yearly_matrices.keys()))

        # Limit number of years displayed
        if len(years) > 4:
            print(f"⚠️  Too many years ({len(years)}), showing only first 4 years")
            years = years[:4]

        n_years = len(years)

        # Use subgridspec: put colorbar row on top (row 0), subplots below (row 1)
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(2, n_years, height_ratios=[1, 12], hspace=0.18)

        cbar_ax = fig.add_subplot(gs[0, :])  # colorbar on top, spanning all columns
        axes = [fig.add_subplot(gs[1, i]) for i in range(n_years)]

        # Calculate unified color range
        all_matrices = [self.yearly_matrices[year].cpu().numpy() for year in years]
        vmin = min(matrix.min() for matrix in all_matrices)
        vmax = max(matrix.max() for matrix in all_matrices)

        im_handles = []

        for i, year in enumerate(years):
            matrix_np = all_matrices[i]
            im = axes[i].imshow(matrix_np, cmap='Reds', aspect='auto',
                                vmin=vmin, vmax=vmax, interpolation='nearest')
            im_handles.append(im)

            axes[i].set_title(f'{year} Average OD Matrix', fontsize=13, fontweight='bold', pad=18)
            axes[i].set_xlabel('Origin Province', fontsize=12, labelpad=12)
            if i == 0:
                axes[i].set_ylabel('Destination Province', fontsize=12, labelpad=12)
            else:
                axes[i].set_ylabel('')

            if self.province_names_en is not None and len(self.province_names_en) <= 31:
                axes[i].set_xticks(range(0, len(self.province_names_en)))
                axes[i].set_yticks(range(0, len(self.province_names_en)))
                axes[i].set_xticklabels(
                    [self.province_names_en[j] for j in range(0, len(self.province_names_en))],
                    rotation=45, ha='right', fontsize=9
                )
                if i == 0:
                    axes[i].set_yticklabels(
                        [self.province_names_en[j] for j in range(0, len(self.province_names_en))],
                        fontsize=9
                    )
                else:
                    axes[i].set_yticklabels([])
            else:
                axes[i].set_xticks([])
                axes[i].set_yticks([])

        # Colorbar on top
        cbar = fig.colorbar(im_handles[0], cax=cbar_ax, orientation='horizontal')
        cbar.set_label('Migration Flow', fontsize=12)
        cbar_ax.xaxis.set_label_position('top')
        cbar_ax.xaxis.set_ticks_position('top')
        cbar.ax.tick_params(labelsize=10)
        # Remove unwanted y ticks
        cbar_ax.yaxis.set_ticks([])
        cbar_ax.yaxis.set_ticklabels([])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparison chart saved to: {save_path}")

        plt.show()
    
    def get_statistics_summary(self, years: Optional[List[int]] = None) -> pd.DataFrame:
        """
        Get statistical summary of OD matrices
        
        Args:
            years: List of years to analyze
            
        Returns:
            DataFrame containing statistical information
        """
        if not self.yearly_matrices:
            raise ValueError("Please load annual OD matrix data first")
        
        if years is None:
            years = sorted(list(self.yearly_matrices.keys()))
        
        stats_data = []
        
        for year in years:
            if year not in self.yearly_matrices:
                continue
                
            matrix = self.yearly_matrices[year].cpu().numpy()
            
            # Calculate statistical indicators
            stats = {
                'Year': year,
                'Total_Flow': matrix.sum(),
                'Max_Flow': matrix.max(),
                'Min_Flow': matrix.min(),
                'Mean_Flow': matrix.mean(),
                'Std_Flow': matrix.std(),
                'Non_Zero_Flows': (matrix > 0).sum(),
                'Intra_Flow': matrix.diagonal().sum(),  # Intra-provincial flow
                'Inter_Flow': matrix.sum() - matrix.diagonal().sum()  # Inter-provincial flow
            }
            stats_data.append(stats)
        
        # Add average row
        if self.average_matrix is not None:
            avg_matrix = self.average_matrix.cpu().numpy()
            avg_stats = {
                'Year': 'Average',
                'Total_Flow': avg_matrix.sum(),
                'Max_Flow': avg_matrix.max(),
                'Min_Flow': avg_matrix.min(),
                'Mean_Flow': avg_matrix.mean(),
                'Std_Flow': avg_matrix.std(),
                'Non_Zero_Flows': (avg_matrix > 0).sum(),
                'Intra_Flow': avg_matrix.diagonal().sum(),
                'Inter_Flow': avg_matrix.sum() - avg_matrix.diagonal().sum()
            }
            stats_data.append(avg_stats)
        
        df = pd.DataFrame(stats_data)
        return df
    
    def print_statistics_summary(self, years: Optional[List[int]] = None) -> None:
        """
        Print OD matrix statistical summary
        
        Args:
            years: List of years to analyze
        """
        df = self.get_statistics_summary(years)
        
        print("\n📊 OD Matrix Statistical Summary:")
        print("=" * 80)
        
        # Format numeric display
        pd.set_option('display.float_format', lambda x: f'{x:.1f}' if abs(x) >= 1 else f'{x:.4f}')
        print(df.to_string(index=False))
        pd.reset_option('display.float_format')
        
        print("=" * 80)


def analyze_od_matrices(base_data_path: str, years: List[int], 
                       device: str = 'cpu', save_plots: bool = True) -> ODMatrixAnalyzer:
    """
    Convenience function: Analyze multi-year OD matrices
    
    Args:
        base_data_path: Data base path
        years: List of years to analyze
        device: Computing device
        save_plots: Whether to save charts
        
    Returns:
        Configured ODMatrixAnalyzer instance
    """
    print("🚀 Starting OD matrix analysis...")
    
    # Create analyzer
    analyzer = ODMatrixAnalyzer(base_data_path, device)
    
    # Load annual data
    analyzer.load_yearly_od_matrices(years)
    
    # Calculate multi-year average
    analyzer.calculate_multi_year_average(years)
    
    # Generate visualizations
    print("\n🎨 Generating visualization charts...")
    
    # 1. Annual comparison
    analyzer.visualize_yearly_comparison(
        years=years,
        save_path="./yearly_od_matrices_comparison.png" if save_plots else None
    )
    
    # 2. Multi-year average matrix
    analyzer.visualize_od_matrix(
        matrix=analyzer.average_matrix,
        title=f"Multi-Year Average OD Matrix ({min(years)}-{max(years)})",
        save_path="./average_od_matrix.png" if save_plots else None,
        cmap='Reds'
    )
    
    # 3. Statistical summary
    analyzer.print_statistics_summary(years)
    
    print("\n✅ OD matrix analysis completed!")
    return analyzer


if __name__ == "__main__":
    pass
