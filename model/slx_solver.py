"""
SLX (Spatial Lag of X) Model Solver

This module implements the Spatial Lag of X model, which extends the basic SIM model
by incorporating spatial dependencies through spatial lags of explanatory variables.

Model Specification:
y = α + X_o β_o + X_d β_d + W_o X_o θ_o + W_d X_d θ_d + γ g + ε

Where:
- y: migration flows
- α: intercept
- X_o, X_d: origin and destination characteristics
- W_o, W_d: spatial weight matrices for origins and destinations
- θ_o, θ_d: spatial lag coefficients
- g: distance/gravity variables
- ε: error term
"""

import torch
import pyro
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings

from base_models import LinearModel, ModelTrainer, DataPreprocessor, to_device, create_adjacency_matrix_from_distance


class SLXModel(LinearModel):
    """
    Spatial Lag of X Model
    
    This model extends the basic SIM by including spatial lags of explanatory variables,
    allowing for spatial spillover effects in the analysis of migration flows.
    """
    
    def __init__(self):
        """Initialize SLX model"""
        super().__init__("SLX")
    
    def get_model_info(self) -> Dict:
        """
        Get information about the model
        
        Returns:
            Dictionary containing model information
        """
        return {
            'name': self.model_name,
            'type': 'Spatial Linear Regression',
            'description': 'Spatial interaction model with spatial lags of explanatory variables',
            'equation': 'y = α + X_o β_o + X_d β_d + W_o X_o θ_o + W_d X_d θ_d + γ g + ε',
            'parameters': ['intercept', 'origin_effects', 'destination_effects', 
                          'origin_spatial_lags', 'destination_spatial_lags', 'distance_effect']
        }


class SLXSolver:
    """
    Comprehensive solver for SLX model with utilities for training, evaluation, and visualization
    """
    
    def __init__(self, device: str = 'cpu', k_neighbors: int = 8):
        """
        Initialize SLX solver
        
        Args:
            device: Computing device ('cpu', 'cuda', 'mps')
            k_neighbors: Number of nearest neighbors for spatial weight matrix (default: 8)
        """
        self.device = torch.device(device)
        self.k_neighbors = k_neighbors
        self.model = SLXModel()
        self.trainer = None
        self.results = {}
        self.adjacency_matrix = None
        
    def create_spatial_weights(self, raw_data: Dict) -> torch.Tensor:
        """
        Create spatial weight matrix from distance information
        
        Args:
            raw_data: Raw data dictionary containing distance matrix
            
        Returns:
            Spatial adjacency matrix
        """
        print(f"🌐 创建空间权重矩阵 (k-最近邻: {self.k_neighbors})...")
        
        # Extract distance matrix
        if 'distance' in raw_data:
            distance_matrix = raw_data['distance']
        elif 'distance_matrix' in raw_data:
            distance_matrix = raw_data['distance_matrix']
        else:
            raise ValueError("原始数据中未找到距离矩阵 ('distance' 或 'distance_matrix')")
        
        # Convert to CPU for adjacency matrix calculation if needed
        distance_cpu = distance_matrix.cpu() if torch.is_tensor(distance_matrix) else distance_matrix
        
        # Create adjacency matrix
        self.adjacency_matrix = create_adjacency_matrix_from_distance(
            distance_cpu, k_neighbors=self.k_neighbors
        ).to(self.device)
        
        print(f"✅ 空间权重矩阵创建完成:")
        print(f"   矩阵大小: {self.adjacency_matrix.shape}")
        print(f"   非零元素: {(self.adjacency_matrix > 0).sum().item()}")
        
        return self.adjacency_matrix
    
    def prepare_data(self, raw_data: Dict) -> Dict:
        """
        Prepare data for SLX model training
        
        Args:
            raw_data: Raw data dictionary containing migration flows and explanatory variables
            
        Returns:
            Prepared data dictionary for SLX model
        """
        print("🔄 准备SLX模型数据...")
        
        # Create spatial weights if not already created
        if self.adjacency_matrix is None:
            self.create_spatial_weights(raw_data)
        
        # Use DataPreprocessor to prepare SLX data
        prepared_data = DataPreprocessor.prepare_slx_data(raw_data, self.adjacency_matrix)
        
        # Move to device
        prepared_data = to_device(prepared_data, self.device)
        
        print(f"✅ 数据准备完成:")
        print(f"   观测数量: {prepared_data['y'].shape[0]}")
        print(f"   特征数量: {prepared_data['X'].shape[1]}")
        print(f"   地区数量: {prepared_data['num_regions']}")
        print(f"   时间周期: {prepared_data['num_periods']}")
        print(f"   包含空间滞后项: ✅")
        
        return prepared_data
    
    def train(self, data: Dict, lr: float = 0.015, num_iterations: int = 3500, 
              verbose: bool = True) -> Tuple[List[float], Dict]:
        """
        Train the SLX model
        
        Args:
            data: Prepared training data
            lr: Learning rate
            num_iterations: Number of training iterations
            verbose: Whether to print training progress
            
        Returns:
            (losses, trained_params): Training losses and model parameters
        """
        print(f"\n{'='*50}")
        print("🚀 训练 SLX 模型 (Spatial Lag of X Model)")
        print(f"学习率: {lr}, 迭代次数: {num_iterations}")
        print(f"设备: {self.device}")
        print(f"{'='*50}")
        
        # Create trainer
        self.trainer = ModelTrainer(
            model=self.model,
            lr=lr,
            num_iterations=num_iterations,
            verbose=verbose,
            device=self.device
        )
        
        # Train model
        losses, trained_params = self.trainer.train(data)
        
        # Store results
        self.results = {
            'model': self.model,
            'data': data,
            'losses': losses,
            'params': trained_params,
            'trainer': self.trainer,
            'device': self.device,
            'adjacency_matrix': self.adjacency_matrix,
            'k_neighbors': self.k_neighbors
        }
        
        print(f"\n✅ SLX模型训练完成!")
        self._print_results(trained_params)
        
        return losses, trained_params
    
    def _print_results(self, params: Dict):
        """
        Print training results in a readable format
        
        Args:
            params: Trained model parameters
        """
        beta = params['beta']
        
        print(f"\n📊 SLX模型参数估计结果:")
        print(f"   截距 (α): {beta[0].item():.4f}")
        print(f"   起点PCGDP (β_o1): {beta[1].item():.4f}")
        print(f"   起点人口 (β_o2): {beta[2].item():.4f}")
        print(f"   终点PCGDP (β_d1): {beta[3].item():.4f}")
        print(f"   终点人口 (β_d2): {beta[4].item():.4f}")
        
        # Spatial lag coefficients
        print(f"   空间滞后系数:")
        print(f"     W_o起点PCGDP (θ_o1): {beta[5].item():.4f}")
        print(f"     W_o起点人口 (θ_o2): {beta[6].item():.4f}")
        print(f"     W_d终点PCGDP (θ_d1): {beta[7].item():.4f}")
        print(f"     W_d终点人口 (θ_d2): {beta[8].item():.4f}")
        
        print(f"   距离 (γ): {beta[9].item():.4f}")
        
        if 'sigma_loc' in params:
            print(f"   误差标准差 (σ): {params['sigma_loc'].item():.4f}")
    
    def predict(self, X_test: torch.Tensor) -> torch.Tensor:
        """
        Make predictions using trained model
        
        Args:
            X_test: Test features (should include spatial lags)
            
        Returns:
            Predicted values
        """
        if self.results is None or 'params' not in self.results:
            raise ValueError("模型尚未训练，请先调用 train() 方法")
        
        beta = self.results['params']['beta']
        X_test = X_test.to(self.device)
        
        return X_test @ beta
    
    def evaluate(self, X_test: torch.Tensor, y_test: torch.Tensor) -> Dict:
        """
        Evaluate model performance on test data
        
        Args:
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary containing evaluation metrics
        """
        # Make predictions
        y_pred = self.predict(X_test)
        y_test = y_test.to(self.device)
        
        # Calculate metrics
        mse = torch.mean((y_pred - y_test) ** 2).item()
        rmse = torch.sqrt(torch.tensor(mse)).item()
        mae = torch.mean(torch.abs(y_pred - y_test)).item()
        
        # R-squared
        ss_res = torch.sum((y_test - y_pred) ** 2)
        ss_tot = torch.sum((y_test - torch.mean(y_test)) ** 2)
        r2 = (1 - ss_res / ss_tot).item()
        
        metrics = {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'n_obs': len(y_test)
        }
        
        print(f"\n📈 SLX模型评估结果:")
        print(f"   均方误差 (MSE): {mse:.4f}")
        print(f"   均方根误差 (RMSE): {rmse:.4f}")
        print(f"   平均绝对误差 (MAE): {mae:.4f}")
        print(f"   决定系数 (R²): {r2:.4f}")
        
        return metrics
    
    def plot_spatial_weights(self, save_path: Optional[str] = None):
        """
        Visualize the spatial weight matrix
        
        Args:
            save_path: Path to save the plot (optional)
        """
        if self.adjacency_matrix is None:
            raise ValueError("空间权重矩阵尚未创建")
        
        plt.figure(figsize=(10, 8))
        
        # Plot adjacency matrix as heatmap
        adj_matrix = self.adjacency_matrix.cpu().numpy()
        plt.imshow(adj_matrix, cmap='Blues', aspect='auto')
        plt.colorbar(label='Connection Strength')
        plt.title(f'Spatial Weight Matrix (k-neighbors = {self.k_neighbors})', 
                 fontsize=14, fontweight='bold')
        plt.xlabel('Region Index')
        plt.ylabel('Region Index')
        
        # Add text annotations for non-zero elements
        n_regions = adj_matrix.shape[0]
        if n_regions <= 20:  # Only add annotations for small matrices
            for i in range(n_regions):
                for j in range(n_regions):
                    if adj_matrix[i, j] > 0:
                        plt.text(j, i, f'{adj_matrix[i, j]:.1f}', 
                               ha='center', va='center', fontsize=8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"空间权重矩阵图已保存到: {save_path}")
        
        plt.show()
    
    def plot_training_progress(self, save_path: Optional[str] = None):
        """
        Plot training loss over iterations
        
        Args:
            save_path: Path to save the plot (optional)
        """
        if self.results is None or 'losses' not in self.results:
            raise ValueError("模型尚未训练，无法绘制训练进度")
        
        losses = self.results['losses']
        
        plt.figure(figsize=(10, 6))
        plt.plot(losses, 'g-', linewidth=2, alpha=0.8)
        plt.title('SLX Model Training Progress', fontsize=14, fontweight='bold')
        plt.xlabel('Iteration', fontsize=12)
        plt.ylabel('Loss (ELBO)', fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # Add annotations
        final_loss = losses[-1]
        plt.annotate(f'Final Loss: {final_loss:.4f}', 
                    xy=(len(losses)-1, final_loss),
                    xytext=(len(losses)*0.7, final_loss*1.1),
                    arrowprops=dict(arrowstyle='->', color='red'),
                    fontsize=10, color='red')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"训练进度图已保存到: {save_path}")
        
        plt.show()
    
    def plot_coefficient_comparison(self, sim_params: Optional[Dict] = None, 
                                  save_path: Optional[str] = None):
        """
        Plot comparison of SLX coefficients, optionally comparing with SIM
        
        Args:
            sim_params: SIM model parameters for comparison (optional)
            save_path: Path to save the plot (optional)
        """
        if self.results is None or 'params' not in self.results:
            raise ValueError("模型尚未训练，无法绘制系数对比")
        
        beta = self.results['params']['beta'].cpu().numpy()
        
        # Define parameter names
        param_names = ['Intercept', 'Orig_PCGDP', 'Orig_Pop', 'Dest_PCGDP', 'Dest_Pop',
                      'W_Orig_PCGDP', 'W_Orig_Pop', 'W_Dest_PCGDP', 'W_Dest_Pop', 'Distance']
        
        plt.figure(figsize=(12, 8))
        
        if sim_params is not None:
            # Compare with SIM model
            sim_beta = sim_params['beta'].cpu().numpy()
            
            # Extend SIM parameters with zeros for spatial lags
            sim_extended = np.zeros(len(param_names))
            sim_extended[[0, 1, 2, 3, 4, 9]] = sim_beta  # Insert SIM params at appropriate positions
            
            x = np.arange(len(param_names))
            width = 0.35
            
            plt.bar(x - width/2, sim_extended, width, label='SIM', alpha=0.7, color='skyblue')
            plt.bar(x + width/2, beta, width, label='SLX', alpha=0.7, color='lightgreen')
            
            plt.title('SIM vs SLX Model Coefficients Comparison', fontsize=14, fontweight='bold')
        else:
            # SLX only
            plt.bar(param_names, beta, alpha=0.7, color='lightgreen')
            plt.title('SLX Model Coefficients', fontsize=14, fontweight='bold')
        
        plt.xlabel('Parameters', fontsize=12)
        plt.ylabel('Coefficient Value', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y')
        
        if sim_params is not None:
            plt.legend()
        
        # Add value labels on bars
        for i, v in enumerate(beta):
            plt.annotate(f'{v:.3f}', 
                        xy=(i + (0.35/2 if sim_params else 0), v),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"系数对比图已保存到: {save_path}")
        
        plt.show()
    
    def analyze_spatial_effects(self) -> Dict:
        """
        Analyze the spatial effects in the model
        
        Returns:
            Dictionary containing spatial effects analysis
        """
        if self.results is None or 'params' not in self.results:
            raise ValueError("模型尚未训练，无法分析空间效应")
        
        beta = self.results['params']['beta']
        
        # Extract spatial lag coefficients
        spatial_lags = {
            'origin_pcgdp': beta[5].item(),
            'origin_pop': beta[6].item(),
            'dest_pcgdp': beta[7].item(),
            'dest_pop': beta[8].item()
        }
        
        # Calculate direct effects (original coefficients)
        direct_effects = {
            'origin_pcgdp': beta[1].item(),
            'origin_pop': beta[2].item(),
            'dest_pcgdp': beta[3].item(),
            'dest_pop': beta[4].item()
        }
        
        # Spatial spillover ratios
        spillover_ratios = {}
        for key in direct_effects:
            if abs(direct_effects[key]) > 1e-6:
                spillover_ratios[key] = spatial_lags[key] / direct_effects[key]
            else:
                spillover_ratios[key] = float('inf') if abs(spatial_lags[key]) > 1e-6 else 0
        
        analysis = {
            'direct_effects': direct_effects,
            'spatial_effects': spatial_lags,
            'spillover_ratios': spillover_ratios,
            'total_spatial_effect': sum(abs(v) for v in spatial_lags.values()),
            'significant_spatial_vars': [k for k, v in spatial_lags.items() if abs(v) > 0.01]
        }
        
        print(f"\n🌐 SLX模型空间效应分析:")
        print(f"   直接效应 vs 空间效应:")
        for var in ['origin_pcgdp', 'origin_pop', 'dest_pcgdp', 'dest_pop']:
            direct = direct_effects[var]
            spatial = spatial_lags[var]
            ratio = spillover_ratios[var]
            print(f"     {var}: 直接={direct:.4f}, 空间={spatial:.4f}, 比率={ratio:.4f}")
        
        return analysis
    
    def save_results(self, filepath: str):
        """
        Save training results to file
        
        Args:
            filepath: Output file path
        """
        if self.results is None:
            raise ValueError("没有可保存的结果，请先训练模型")
        
        torch.save(self.results, filepath)
        print(f"SLX模型结果已保存到: {filepath}")
    
    def load_results(self, filepath: str):
        """
        Load training results from file
        
        Args:
            filepath: Input file path
        """
        self.results = torch.load(filepath, map_location=self.device)
        self.model = self.results['model']
        self.trainer = self.results['trainer']
        self.adjacency_matrix = self.results.get('adjacency_matrix')
        self.k_neighbors = self.results.get('k_neighbors', 8)
        print(f"SLX模型结果已从 {filepath} 加载")
    
    def get_parameter_summary(self) -> Dict:
        """
        Get a summary of model parameters
        
        Returns:
            Dictionary containing parameter summary
        """
        if self.results is None or 'params' not in self.results:
            raise ValueError("模型尚未训练，无法获取参数摘要")
        
        params = self.results['params']
        beta = params['beta']
        
        param_names = ['Intercept', 'Origin_PCGDP', 'Origin_Pop', 'Dest_PCGDP', 'Dest_Pop',
                      'Spatial_Origin_PCGDP', 'Spatial_Origin_Pop', 
                      'Spatial_Dest_PCGDP', 'Spatial_Dest_Pop', 'Distance']
        
        summary = {
            'parameter_names': param_names,
            'estimates': beta.cpu().numpy().tolist(),
            'model_info': self.model.get_model_info(),
            'spatial_analysis': self.analyze_spatial_effects()
        }
        
        if 'sigma_loc' in params:
            summary['sigma'] = params['sigma_loc'].item()
        
        return summary


# Convenience function for quick SLX model training
def train_slx_model(data: Dict, lr: float = 0.015, num_iterations: int = 3500, 
                   device: str = 'cpu', k_neighbors: int = 8, verbose: bool = True) -> SLXSolver:
    """
    Convenience function to quickly train a SLX model
    
    Args:
        data: Raw data dictionary
        lr: Learning rate
        num_iterations: Number of training iterations
        device: Computing device
        k_neighbors: Number of nearest neighbors for spatial weights (default: 8)
        verbose: Whether to print progress
        
    Returns:
        Trained SLXSolver instance
    """
    solver = SLXSolver(device=device, k_neighbors=k_neighbors)
    prepared_data = solver.prepare_data(data)
    solver.train(prepared_data, lr=lr, num_iterations=num_iterations, verbose=verbose)
    return solver
