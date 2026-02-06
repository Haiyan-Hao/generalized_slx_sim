#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
广义SLX模型求解器
Generalized SLX (G-SLX) Solver with learnable weight matrices

基于Generalized_SIM_8_SLX.ipynb实现，使用mask_matrix来约束权重矩阵
"""

import torch
import torch.nn as nn
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
import numpy as np
import time
from typing import Dict, List, Tuple, Optional

from model_utils import (
    ModelResultsPrinter, ModelPlotter, ModelEvaluator, 
    ModelSaver, ParameterSummarizer,
    print_training_header, print_data_info, print_training_completion
)


class GSLXSolver:
    """Generalized SLX Model Solver"""
    
    def __init__(self, device: str = 'cpu'):
        self.device = torch.device(device)
        # For MPS devices, Dirichlet distributions need to use CPU
        self.dirichlet_device = torch.device('cpu') if device == 'mps' else self.device
        self.prepared_data = None
        self.losses = []
        self.parameters = {}
        self.mask_matrix = None
        
    def set_mask_matrix(self, mask_matrix: torch.Tensor):
        """Set mask matrix to constrain W1 and W2"""
        self.mask_matrix = mask_matrix.to(self.device)
        # Compute mask matrix valid connection information
        self._compute_mask_info()
        print(f"✓ Mask matrix set successfully, shape: {self.mask_matrix.shape}")
    
    def _compute_mask_info(self):
        """Compute mask matrix valid connection information"""
        if self.mask_matrix is None:
            return
            
        # Calculate valid connections per row (excluding diagonal)
        num_regions = self.mask_matrix.shape[0]
        self.valid_connections_per_row = []
        self.valid_indices_per_row = []
        
        for i in range(num_regions):
            # Get valid connections for row i (excluding diagonal and mask=1)
            valid_mask = self.mask_matrix[i].clone()
            valid_mask[i] = 0  # Exclude diagonal
            valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            
            self.valid_connections_per_row.append(len(valid_indices))
            self.valid_indices_per_row.append(valid_indices)
        
        # Calculate total valid connections (for Dirichlet distribution parameter size)
        self.total_valid_connections = sum(self.valid_connections_per_row)
        print(f"  Valid connections per row: {self.valid_connections_per_row}")
        print(f"  Total valid connections: {self.total_valid_connections}")
        
    def _construct_weight_matrix_with_mask(self, W_raw: torch.Tensor, num_regions: int) -> torch.Tensor:
        """
        Construct weight matrix using mask matrix
        
        Args:
            W_raw: Raw weight parameters (num_regions, max_connections),
                   where max_connections is the maximum valid connections per row
            num_regions: Number of regions
            
        Returns:
            W: Complete weight matrix (n, n), filled according to mask matrix
        """
        W = torch.zeros(num_regions, num_regions, device=self.device)
        
        if self.mask_matrix is None:
            # If no mask matrix, use original method
            for i in range(num_regions):
                non_diag_indices = [j for j in range(num_regions) if i != j]
                for idx, j in enumerate(non_diag_indices):
                    if idx < W_raw.shape[1]:
                        W[i, j] = W_raw[i, idx]
        else:
            # Fill according to mask matrix and pre-computed valid connection info
            for i in range(num_regions):
                valid_indices = self.valid_indices_per_row[i]
                num_valid = len(valid_indices)
                
                if num_valid > 0:
                    # Extract corresponding weight values from W_raw
                    for idx, j in enumerate(valid_indices):
                        if idx < W_raw.shape[1]:
                            W[i, j] = W_raw[i, idx]
        
        # Row normalization (only normalize non-zero rows)
        row_sums = W.sum(dim=1, keepdim=True)
        row_sums[row_sums == 0] = 1.0  # Avoid division by zero
        W = W / row_sums
        
        return W
    
    def _calculate_weight_matrices(self, W1: torch.Tensor, W2: torch.Tensor, num_regions: int, 
                                  exclude_intra_flows: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """计算Kronecker积权重矩阵"""
        # 计算 W_o 和 W_d
        I = torch.eye(num_regions, device=self.device)
        W_o_full = torch.kron(W1, I)  # 完整的Origin权重矩阵
        W_d_full = torch.kron(I, W2)  # 完整的Destination权重矩阵
        
        if exclude_intra_flows:
            # 创建排除内部流的索引mask
            n = num_regions
            inter_indices = []
            for i in range(n):
                for j in range(n):
                    if i != j:  # 排除内部流 (i==j)
                        inter_indices.append(i * n + j)
            
            inter_indices = torch.tensor(inter_indices, device=self.device)
            
            # 提取区域间流对应的权重矩阵子块
            W_o = W_o_full[inter_indices][:, inter_indices]
            W_d = W_d_full[inter_indices][:, inter_indices]
        else:
            W_o = W_o_full
            W_d = W_d_full
        
        return W_o, W_d
    
    def _compute_spatial_lag_X(self, X: torch.Tensor, W_o: torch.Tensor, W_d: torch.Tensor, 
                              num_obs: int, num_periods: int, exclude_intra_flows: bool = False) -> torch.Tensor:
        """
        计算空间滞后项 WX
        
        Args:
            X: 自变量矩阵 (total_obs, num_features)
            W_o: Origin权重矩阵 (n^2, n^2) 或 (n*(n-1), n*(n-1))
            W_d: Destination权重矩阵 (n^2, n^2) 或 (n*(n-1), n*(n-1))
            num_obs: 每期观测数量
            num_periods: 时间期数
            exclude_intra_flows: 是否排除内部流
            
        Returns:
            WX: 空间滞后项 (total_obs, 2*num_features_lag)
        """
        # 提取需要计算空间滞后的特征（origin和destination特征）
        # 假设X的结构是: [intercept, origin_features, destination_features, distance]
        num_features_per_group = (X.shape[1] - 2) // 2  # 去掉截距和距离
        
        origin_features = X[:, 1:1+num_features_per_group]  # Origin特征
        dest_features = X[:, 1+num_features_per_group:-1]   # Destination特征
        
        total_obs = X.shape[0]
        
        # 重塑为时间-空间面板形式: (num_periods, num_obs, num_features_per_group)
        origin_panel = origin_features.view(num_periods, num_obs, num_features_per_group)
        dest_panel = dest_features.view(num_periods, num_obs, num_features_per_group)
        
        # 计算每个时间期的空间滞后
        WoXo_list = []
        WdXd_list = []
        
        for t in range(num_periods):
            # 当前时间期的特征: (num_obs, num_features_per_group)
            X_o_t = origin_panel[t]  # (num_obs, num_features_per_group)
            X_d_t = dest_panel[t]    # (num_obs, num_features_per_group)
            
            # 如果排除内部流，W_o和W_d的维度应该已经匹配数据
            # 如果包含内部流但数据是排除的，需要从W中提取相应的子矩阵
            
            # 
            WoXo_t = torch.matmul(W_o, X_o_t)  # (num_obs, num_features_per_group)
            WdXd_t = torch.matmul(W_d, X_d_t)  # (num_obs, num_features_per_group)
            
            WoXo_list.append(WoXo_t)
            WdXd_list.append(WdXd_t)
        
        # 重新展平为原始形状: (total_obs, num_features_per_group)
        WoXo = torch.cat(WoXo_list, dim=0)
        WdXd = torch.cat(WdXd_list, dim=0)
        
        # 合并空间滞后项
        WX = torch.cat([WoXo, WdXd], dim=1)
        
        return WX
    
    def model(self, data: Dict):
        """广义SLX模型的Pyro模型定义"""
        num_beta = int(data["X"].shape[1] * 2 - 2)  # 计算beta参数数量
        num_regions = data["num_regions"]
        num_periods = data["num_periods"]
        num_obs = data["num_obs"]
        total_obs = data["y"].shape[0]
        alpha = data.get('alpha', 1.0)
        
        # Beta参数的先验分布
        beta = pyro.sample("beta", dist.Normal(torch.zeros(num_beta, device=self.device), 
                                              torch.ones(num_beta, device=self.device)).to_event(1))
        
        # W1和W2的先验分布（Dirichlet分布）- 在MPS上使用CPU
        # 根据mask矩阵确定每行的最大有效连接数
        if self.mask_matrix is not None:
            max_connections = max(self.valid_connections_per_row) if self.valid_connections_per_row else num_regions - 1
        else:
            max_connections = num_regions - 1
            
        prior_concentration1 = torch.ones(num_regions, max_connections, device=self.dirichlet_device) * alpha
        W1_raw = pyro.sample("W1_raw", dist.Dirichlet(prior_concentration1).to_event(1))
        
        prior_concentration2 = torch.ones(num_regions, max_connections, device=self.dirichlet_device) * alpha
        W2_raw = pyro.sample("W2_raw", dist.Dirichlet(prior_concentration2).to_event(1))
        
        # 如果使用MPS，将Dirichlet采样结果移动到MPS设备
        if self.device.type == 'mps' and self.dirichlet_device.type == 'cpu':
            W1_raw = W1_raw.to(self.device)
            W2_raw = W2_raw.to(self.device)
        
        # 构建权重矩阵（应用mask）
        W1 = self._construct_weight_matrix_with_mask(W1_raw, num_regions)
        W2 = self._construct_weight_matrix_with_mask(W2_raw, num_regions)
        
        # 获取是否排除内部流的标志
        exclude_intra_flows = data.get('exclude_intra_flows', False)
        
        # 计算Kronecker积权重矩阵
        W_o, W_d = self._calculate_weight_matrices(W1, W2, num_regions, exclude_intra_flows)
        
        # 计算空间滞后项
        WX = self._compute_spatial_lag_X(data['X'], W_o, W_d, num_obs, num_periods, exclude_intra_flows)
        
        # 构建增强的X矩阵：[X_base, WX, distance]
        X_combined = torch.cat([
            data['X'][:, 0:5],  # [intercept, origin_features, destination_features]
            WX,                 # 空间滞后项
            data['X'][:, 5:6]   # distance
        ], dim=1)
        
        # 误差项的先验分布
        sigma_sq = pyro.sample("sigma_sq", dist.InverseGamma(torch.tensor(0.1, device=self.device), 
                                                            torch.tensor(0.1, device=self.device)))
        
        # 似然函数
        mean = X_combined @ beta
        with pyro.plate("data", total_obs):
            pyro.sample("obs", dist.Normal(mean, torch.sqrt(sigma_sq)), obs=data["y"])
    
    def guide(self, data: Dict):
        """广义SLX模型的Pyro变分指导函数"""
        num_regions = data["num_regions"]
        num_beta = int(data["X"].shape[1] * 2 - 2)
        alpha = data.get('alpha', 1.0)
        
        # Beta参数的变分分布
        beta_loc = pyro.param("beta_loc", torch.randn(num_beta, device=self.device))
        beta_scale = pyro.param("beta_scale", torch.ones(num_beta, device=self.device), 
                               constraint=dist.constraints.positive)
        
        # W1权重矩阵的变分分布 (Dirichlet在MPS上使用CPU)
        # 根据mask矩阵确定每行的最大有效连接数
        if self.mask_matrix is not None:
            max_connections = max(self.valid_connections_per_row) if self.valid_connections_per_row else num_regions - 1
        else:
            max_connections = num_regions - 1
            
        W1_concentration = pyro.param("W1_concentration", 
                                     torch.ones(num_regions, max_connections, device=self.dirichlet_device) * alpha,
                                     constraint=dist.constraints.positive)
        
        # W2权重矩阵的变分分布 (Dirichlet在MPS上使用CPU)
        W2_concentration = pyro.param("W2_concentration", 
                                     torch.ones(num_regions, max_connections, device=self.dirichlet_device) * alpha,
                                     constraint=dist.constraints.positive)
        
        # 误差项的变分分布
        sigma_loc = pyro.param("sigma_loc", torch.tensor(1.0, device=self.device), 
                              constraint=dist.constraints.positive)
        sigma_scale = pyro.param("sigma_scale", torch.tensor(0.1, device=self.device), 
                                constraint=dist.constraints.positive)
        
        # 采样
        pyro.sample("beta", dist.Normal(beta_loc, beta_scale).to_event(1))
        pyro.sample("W1_raw", dist.Dirichlet(W1_concentration).to_event(1))
        pyro.sample("W2_raw", dist.Dirichlet(W2_concentration).to_event(1))
        pyro.sample("sigma_sq", dist.LogNormal(sigma_loc, sigma_scale))
    
    
    def train(self, data: Dict, lr: float = 0.02, num_iterations: int = 2500, 
              verbose: bool = True) -> Tuple[List[float], Dict]:
        """
        Train Generalized SLX model
        
        Args:
            data: Training data
            lr: Learning rate
            num_iterations: Number of iterations
            verbose: Whether to show training progress
            
        Returns:
            losses: Loss history
            parameters: Trained parameters
        """
        print_training_header("Generalized SLX", lr, num_iterations, str(self.device))
        
        start_time = time.time()
        
        # Ensure data is on correct device
        for key, value in data.items():
            if torch.is_tensor(value):
                data[key] = value.to(self.device)
        
        # Clear parameter store
        pyro.clear_param_store()
        
        # Set up optimizer and SVI
        optimizer = Adam({"lr": lr, "betas": (0.9, 0.999), "eps": 1e-8})
        svi = SVI(self.model, self.guide, optimizer, loss=Trace_ELBO())
        
        losses = []
        
        # Training loop
        for i in range(num_iterations):
            loss = svi.step(data)
            losses.append(loss)
            
            if verbose and i % 1000 == 0:
                elapsed = time.time() - start_time
                print(f"Iteration {i:5d}: Loss = {loss:.4f} | Elapsed: {elapsed:.1f}s")
        
        # Extract trained parameters
        parameters = self._extract_parameters(data)
        
        # Store results
        self.losses = losses
        self.parameters = parameters
        self.prepared_data = data
        
        total_time = time.time() - start_time
        print_training_completion("Generalized SLX")
        print(f"Total time: {total_time:.2f}s (avg {total_time/num_iterations*1000:.2f}ms/iter)")
        
        # Display parameter results
        ModelResultsPrinter.print_gslx_results(parameters)
        
        return losses, parameters
    
    def _extract_parameters(self, data: Dict) -> Dict:
        """Extract trained parameters"""
        params = {
            "beta": pyro.param("beta_loc").detach().cpu(),
            "beta_scale": pyro.param("beta_scale").detach().cpu(),
            "sigma_loc": pyro.param("sigma_loc").detach().cpu(),
            "sigma_scale": pyro.param("sigma_scale").detach().cpu()
        }
        
        # 提取权重矩阵参数
        if 'W1_concentration' in pyro.get_param_store():
            W1_concentration = pyro.param("W1_concentration").detach().cpu()
            params["W1_concentration"] = W1_concentration
            params["W1_raw"] = W1_concentration / W1_concentration.sum(dim=1, keepdim=True)
        
        if 'W2_concentration' in pyro.get_param_store():
            W2_concentration = pyro.param("W2_concentration").detach().cpu()
            params["W2_concentration"] = W2_concentration
            params["W2_raw"] = W2_concentration / W2_concentration.sum(dim=1, keepdim=True)
        
        return params
    
    def _print_parameter_summary(self, parameters: Dict):
        """打印参数估计结果摘要"""
        print(f"\n✅ 广义SLX模型训练完成!")
        print(f"\n📊 广义SLX模型参数估计结果:")
        
        beta = parameters["beta"]
        print(f"   截距 (α): {beta[0]:.4f}")
        
        # 根据特征数量动态显示参数
        feature_names = ['起点人口', '起点PCGDP', '终点人口', '终点PCGDP']
        
        # Origin和Destination特征
        for i, name in enumerate(feature_names):
            if i + 1 < len(beta):
                print(f"   {name} (β_{i+1}): {beta[i+1]:.4f}")
        
        # 空间滞后系数
        spatial_start_idx = len(feature_names) + 1
        spatial_names = ['W1起点人口', 'W1起点PCGDP', 'W1终点人口', 'W1终点PCGDP',
                        'W2起点人口', 'W2起点PCGDP', 'W2终点人口', 'W2终点PCGDP']
        
        print(f"   空间滞后系数:")
        for i, name in enumerate(spatial_names):
            param_idx = spatial_start_idx + i
            if param_idx < len(beta):
                print(f"     {name} (θ_{i+1}): {beta[param_idx]:.4f}")
        
        # 距离系数
        if len(beta) > spatial_start_idx + len(spatial_names):
            print(f"   距离 (γ): {beta[-1]:.4f}")
        
        # 误差标准差
        print(f"   误差标准差 (σ): {parameters['sigma_loc']:.4f}")
    
    def get_results(self) -> Dict:
        """Get training results"""
        results = {
            'final_elbo': self.losses[-1] if self.losses else 0.0,
            'elbo_history': self.losses,
            'parameters': self.parameters,
            'model_type': 'Generalized SLX'
        }
        
        # Add reconstructed weight matrices if available
        if 'W1_raw' in self.parameters and 'W2_raw' in self.parameters:
            # Reconstruct full weight matrices from raw parameters
            W1_raw = self.parameters['W1_raw']
            W2_raw = self.parameters['W2_raw']
            
            # Determine number of regions from W1_raw shape
            num_regions = W1_raw.shape[0]
            
            # Reconstruct full weight matrices
            W1_learned = self._construct_weight_matrix_with_mask(W1_raw, num_regions)
            W2_learned = self._construct_weight_matrix_with_mask(W2_raw, num_regions)
            
            results['W1_learned'] = W1_learned
            results['W2_learned'] = W2_learned
        
        return results
    
    def predict(self, X_test: torch.Tensor) -> torch.Tensor:
        """
        Make predictions using trained model
        
        Args:
            X_test: Test data features
            
        Returns:
            Predicted values
        """
        if not self.parameters:
            raise ValueError("Model must be trained before making predictions")
        
        with torch.no_grad():
            beta = self.parameters['beta_loc']
            return torch.matmul(X_test.to(self.device), beta.to(self.device))
    
    def evaluate(self, X_test: torch.Tensor, y_test: torch.Tensor) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary containing evaluation metrics
        """
        y_pred = self.predict(X_test)
        metrics = ModelEvaluator.calculate_metrics(y_pred, y_test.to(self.device))
        ModelResultsPrinter.print_evaluation_results(metrics, "Generalized SLX")
        return metrics
    
    def plot_training_progress(self, save_path: Optional[str] = None):
        """Plot training progress"""
        if not self.losses:
            print("No training history available")
            return
        ModelPlotter.plot_training_progress(self.losses, "Generalized SLX", save_path)
    
    def plot_learned_weights(self, save_path: Optional[str] = None):
        """Visualize learned spatial weight matrices"""
        if 'W1' not in self.parameters or 'W2' not in self.parameters:
            print("Spatial weight matrices not available")
            return
        
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot W1
        W1_np = self.parameters['W1'].detach().cpu().numpy()
        im1 = ax1.imshow(W1_np, cmap='viridis', aspect='auto')
        ax1.set_title('Learned Spatial Weight Matrix W1', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Destination Region')
        ax1.set_ylabel('Origin Region')
        plt.colorbar(im1, ax=ax1, label='Weight Value')
        
        # Plot W2
        W2_np = self.parameters['W2'].detach().cpu().numpy()
        im2 = ax2.imshow(W2_np, cmap='viridis', aspect='auto')
        ax2.set_title('Learned Spatial Weight Matrix W2', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Destination Region')
        ax2.set_ylabel('Origin Region')
        plt.colorbar(im2, ax=ax2, label='Weight Value')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Learned weights plot saved to: {save_path}")
        
        plt.show()
    
    def save_results(self, filepath: str):
        """Save training results to file"""
        results = self.get_results()
        ModelSaver.save_results(results, filepath, "Generalized SLX")
    
    def load_results(self, filepath: str):
        """Load training results from file"""
        results = ModelSaver.load_results(filepath, str(self.device))
        self.losses = results.get('elbo_history', [])
        self.parameters = {k: v for k, v in results.items() 
                          if k not in ['elbo_history', 'model_type', 'save_timestamp']}
    
    def get_parameter_summary(self) -> Dict:
        """Get parameter summary"""
        if not self.parameters:
            return {}
        return ParameterSummarizer.get_parameter_summary(self.parameters, "Generalized SLX")


def train_g_slx_model(data: Dict, mask_matrix: torch.Tensor, lr: float = 0.02, 
                      num_iterations: int = 2500, device: str = 'cpu', 
                      alpha: float = 1.0, verbose: bool = True) -> GSLXSolver:
    """
    Convenience function: Quick training of Generalized SLX model
    
    Args:
        data: Training data dictionary
        mask_matrix: Weight matrix constraint mask
        lr: Learning rate
        num_iterations: Number of iterations
        device: Computing device
        alpha: Dirichlet prior concentration parameter
        verbose: Whether to show training progress
        
    Returns:
        Trained GSLXSolver instance
    """
    # Add alpha parameter to data
    data['alpha'] = alpha
    
    # Create solver
    solver = GSLXSolver(device=device)
    solver.set_mask_matrix(mask_matrix)
    
    # Train model
    solver.train(data, lr=lr, num_iterations=num_iterations, verbose=verbose)
    
    return solver


if __name__ == "__main__":
    print("Generalized SLX Model Solver")
    print("Usage:")
    print("1. Create GSLXSolver instance")
    print("2. Set mask matrix")
    print("3. Call train method for training")
    print("4. Use get_results to obtain results")
