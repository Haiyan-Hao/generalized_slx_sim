"""
Base Model Classes and Training Framework for Spatial Interaction Models

This module contains the foundational classes extracted from Generalized_SIM_8_SLX.ipynb:
- BaseModel: Base class for all spatial interaction models
- LinearModel: Base class for linear models (SIM, SLX)
- ModelTrainer: Unified training framework with GPU acceleration
- DataPreprocessor: Data preprocessing utilities
"""

import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
import numpy as np
from typing import Dict, Tuple, List, Optional
import time


def to_device(data: Dict, device: torch.device) -> Dict:
    """
    Move data dictionary to specified device
    
    Args:
        data: Dictionary containing tensors and other data
        device: Target device
        
    Returns:
        Data dictionary with tensors moved to device
    """
    device_data = {}
    for key, value in data.items():
        if torch.is_tensor(value):
            device_data[key] = value.to(device)
        else:
            device_data[key] = value
    return device_data


def calculate_weight_matrices(W1: torch.Tensor, W2: torch.Tensor, num_regions: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate origin and destination weight matrices for spatial models
    
    Args:
        W1: First weight matrix (n x n)
        W2: Second weight matrix (n x n)
        num_regions: Number of regions
        
    Returns:
        (W_o, W_d): Origin and destination weight matrices
    """
    # Create identity matrix for Kronecker products
    I = torch.eye(num_regions, device=W1.device)
    
    # Calculate spatial weight matrices
    W_o = torch.kron(W1, I)  # Origin weights: (n²) x (n²)
    W_d = torch.kron(I, W2)  # Destination weights: (n²) x (n²)
    
    return W_o, W_d


def create_adjacency_matrix_from_distance(distance_matrix: torch.Tensor, k_neighbors: int = 8) -> torch.Tensor:
    """
    Create adjacency matrix based on k-nearest neighbors from distance matrix
    
    Args:
        distance_matrix: Distance matrix (n x n)
        k_neighbors: Number of nearest neighbors
        
    Returns:
        Adjacency matrix (n x n)
    """
    n = distance_matrix.shape[0]
    device = distance_matrix.device
    adjacency_matrix = torch.zeros_like(distance_matrix, device=device)
    
    for i in range(n):
        distances = distance_matrix[i]
        # Get k+1 nearest neighbors (including self) and exclude self
        _, indices = torch.topk(distances, k_neighbors + 1, largest=False)
        indices = indices[1:]  # Exclude self (distance 0)
        adjacency_matrix[i, indices] = 1.0
    
    return adjacency_matrix


class BaseModel:
    """Base class for all spatial interaction models"""
    
    def __init__(self, model_name: str):
        """
        Initialize base model
        
        Args:
            model_name: Name of the model
        """
        self.model_name = model_name
        self.trained_params = None
        self.losses = None
    
    def _get_beta_prior(self, num_beta: int, device: torch.device = None) -> dist.Distribution:
        """
        Standard beta prior distribution
        
        Args:
            num_beta: Number of beta parameters
            device: Device to place tensors on
            
        Returns:
            Prior distribution for beta parameters
        """
        if device is None:
            device = torch.device('cpu')
        return dist.Normal(torch.zeros(num_beta, device=device), 
                          torch.ones(num_beta, device=device)).to_event(1)
    
    def _get_sigma_prior(self) -> dist.Distribution:
        """
        Standard sigma prior distribution
        
        Returns:
            Prior distribution for sigma parameter
        """
        return dist.InverseGamma(0.1, 0.1)
    
    def model(self, data: Dict):
        """
        Pyro model function - to be implemented by subclasses
        
        Args:
            data: Data dictionary
        """
        raise NotImplementedError("Subclasses must implement the model method")
    
    def guide(self, data: Dict):
        """
        Pyro guide function - to be implemented by subclasses
        
        Args:
            data: Data dictionary
        """
        raise NotImplementedError("Subclasses must implement the guide method")


class LinearModel(BaseModel):
    """Base class for linear models (SIM, SLX)"""
    
    def model(self, data: Dict):
        """
        Linear model implementation
        
        Args:
            data: Data dictionary containing 'X' and 'y'
        """
        num_obs, num_beta = data["X"].shape
        device = data["X"].device
        
        # Sample parameters
        beta = pyro.sample("beta", self._get_beta_prior(num_beta, device))
        sigma_sq = pyro.sample("sigma_sq", self._get_sigma_prior())
        
        # Calculate mean
        mean = data["X"] @ beta
        
        # Likelihood
        with pyro.plate("data", num_obs):
            pyro.sample("obs", dist.Normal(mean, torch.sqrt(sigma_sq)), obs=data["y"])
    
    def guide(self, data: Dict):
        """
        Variational guide for linear models
        
        Args:
            data: Data dictionary containing 'X' and 'y'
        """
        num_obs, num_beta = data["X"].shape
        device = data["X"].device
        
        # Variational parameters for beta
        beta_loc = pyro.param("beta_loc", torch.randn(num_beta, device=device))
        beta_scale = pyro.param("beta_scale", torch.ones(num_beta, device=device), 
                               constraint=dist.constraints.positive)
        
        # Variational parameters for sigma
        sigma_loc = pyro.param("sigma_loc", torch.tensor(1.0, device=device), 
                              constraint=dist.constraints.positive)
        sigma_scale = pyro.param("sigma_scale", torch.tensor(0.1, device=device), 
                                constraint=dist.constraints.positive)
        
        # Sample from variational distributions
        pyro.sample("beta", dist.Normal(beta_loc, beta_scale).to_event(1))
        pyro.sample("sigma_sq", dist.LogNormal(sigma_loc, sigma_scale))


class ModelTrainer:
    """Unified training framework for all models with GPU acceleration"""
    
    def __init__(self, model: BaseModel, lr: float = 0.02, num_iterations: int = 20000, 
                 verbose: bool = True, device: Optional[torch.device] = None):
        """
        Initialize model trainer
        
        Args:
            model: Model to train
            lr: Learning rate
            num_iterations: Number of training iterations
            verbose: Whether to print progress
            device: Device to use for training
        """
        self.model = model
        self.lr = lr
        self.num_iterations = num_iterations
        self.verbose = verbose
        self.device = device if device is not None else torch.device('cpu')
    
    def train(self, data: Dict) -> Tuple[List[float], Dict]:
        """
        Train a model using SVI with GPU acceleration
        
        Args:
            data: Training data dictionary
            
        Returns:
            (losses, trained_params): Training losses and extracted parameters
        """
        start_time = time.time()
        
        # Move data to device
        data = to_device(data, self.device)
        
        # Clear parameter store
        pyro.clear_param_store()
        
        # Setup optimizer and SVI
        optimizer = Adam({"lr": self.lr, "betas": (0.9, 0.999), "eps": 1e-8})
        svi = SVI(self.model.model, self.model.guide, optimizer, loss=Trace_ELBO())
        
        # Training loop
        losses = []
        for i in range(self.num_iterations):
            loss = svi.step(data)
            losses.append(loss)
            
            if self.verbose and i % 1000 == 0:
                self._print_progress(i, loss, data, start_time)
        
        # Extract trained parameters
        trained_params = self._extract_params(data)
        
        # Store results in model
        self.model.losses = losses
        self.model.trained_params = trained_params
        
        total_time = time.time() - start_time
        if self.verbose:
            print(f"🚀 训练完成! 总用时: {total_time:.2f}秒 (平均 {total_time/self.num_iterations*1000:.2f}ms/迭代)")
        
        return losses, trained_params
    
    def _print_progress(self, iteration: int, loss: float, data: Dict, start_time: float):
        """
        Print training progress
        
        Args:
            iteration: Current iteration
            loss: Current loss
            data: Training data
            start_time: Training start time
        """
        elapsed_time = time.time() - start_time
        print(f"Iteration {iteration:5d}: Loss = {loss:.4f} | Elapsed: {elapsed_time:.1f}s")
    
    def _extract_params(self, data: Dict) -> Dict:
        """
        Extract trained parameters from pyro param store
        
        Args:
            data: Training data dictionary
            
        Returns:
            Dictionary of trained parameters
        """
        params = {
            "beta": pyro.param("beta_loc").detach(),
            "beta_scale": pyro.param("beta_scale").detach(),
        }
        
        # Extract sigma parameters if available
        if 'sigma_loc' in pyro.get_param_store():
            params["sigma_loc"] = pyro.param("sigma_loc").detach()
            params["sigma_scale"] = pyro.param("sigma_scale").detach()
        
        # Extract weight matrix parameters if available (for Generalized models)
        if 'W1_concentration' in pyro.get_param_store():
            W1_concentration = pyro.param("W1_concentration").detach()
            params["W1_raw"] = W1_concentration / W1_concentration.sum(dim=1, keepdim=True)
        
        if 'W2_concentration' in pyro.get_param_store():
            W2_concentration = pyro.param("W2_concentration").detach()
            params["W2_raw"] = W2_concentration / W2_concentration.sum(dim=1, keepdim=True)
        
        return params


class DataPreprocessor:
    """Data preprocessing utilities for spatial interaction models"""
    
    @staticmethod
    def prepare_sim_data(raw_data: Dict) -> Dict:
        """
        Prepare data for SIM model (simple regression)
        
        Args:
            raw_data: Raw data dictionary
            
        Returns:
            Prepared data for SIM model
        """
        # 根据X矩阵的实际列数动态选择特征
        X = raw_data['X']
        if X.shape[1] == 6:
            # 新格式: [intercept, log_pop_o, log_pcgdp_o, log_pop_d, log_pcgdp_d, log_distance]
            selected_X = X
        else:
            # 旧格式: 使用原来的列选择
            selected_X = X[:, [0, 1, 2, 3, 4, 9]] if X.shape[1] > 9 else X
        
        return {
            'y': raw_data['y'],
            'X': selected_X,
            'num_regions': raw_data.get('num_regions', raw_data.get('n', 31)),
            'num_periods': raw_data.get('num_periods', raw_data.get('T', 1)),
            'num_obs': raw_data['num_obs']
        }
    
    @staticmethod
    def prepare_slx_data(raw_data: Dict, adjacency_matrix: torch.Tensor) -> Dict:
        """
        Prepare data for SLX model (with spatial lags)
        
        Args:
            raw_data: Raw data dictionary
            adjacency_matrix: Spatial adjacency matrix
            
        Returns:
            Prepared data for SLX model
        """
        num_regions = raw_data['num_regions']
        num_periods = raw_data['num_periods']
        num_obs = raw_data['num_obs']
        
        # Calculate spatial weight matrices
        W_o, W_d = calculate_weight_matrices(adjacency_matrix, adjacency_matrix, num_regions)
        
        # Compute spatial lags
        WX = DataPreprocessor._compute_spatial_lag_X_vectorized(
            raw_data['X'], W_o, W_d, num_obs, num_periods
        )
        
        # Combine original and spatial lag features
        X_slx = torch.cat([
            raw_data['X'][:, [0, 1, 2, 3, 4]],  # intercept, X_o, X_d
            WX,  # spatial lags
            raw_data['X'][:, [9]]  # distance
        ], dim=1)
        
        return {
            'y': raw_data['y'],
            'X': X_slx,
            'num_regions': num_regions,
            'num_periods': num_periods,
            'num_obs': num_obs,
            'W_o': W_o,
            'W_d': W_d
        }
    
    @staticmethod
    def prepare_generalized_slx_data(raw_data: Dict) -> Dict:
        """
        Prepare data for Generalized SLX model
        
        Args:
            raw_data: Raw data dictionary
            
        Returns:
            Prepared data for Generalized SLX model
        """
        # Base X variables (without spatial lags)
        X_base = torch.cat([
            raw_data['X'][:, 0:5],   # Intercept, X_o, X_d
            raw_data['X'][:, 9:10]   # Distance
        ], dim=1)

        prepared_data = {
            'y': raw_data['y'],
            'X': X_base,
            'X_full_for_lag': raw_data['X'],  # Full X for internal lag computation
            'num_regions': raw_data['num_regions'],
            'num_periods': raw_data['num_periods'],
            'num_obs': raw_data['num_obs']
        }
        
        # Add alpha parameter if available
        if 'alpha' in raw_data:
            prepared_data['alpha'] = raw_data['alpha']
        else:
            prepared_data['alpha'] = 1.0  # Default value
        
        return prepared_data
    
    @staticmethod
    def _compute_spatial_lag_X_vectorized(X_raw: torch.Tensor, W_o: torch.Tensor, W_d: torch.Tensor, 
                                        num_obs: int, num_periods: int, num_features_per_group: int = 2) -> torch.Tensor:
        """
        Compute spatial lag of X variables using vectorized operations
        
        Args:
            X_raw: Raw X matrix
            W_o: Origin weight matrix
            W_d: Destination weight matrix
            num_obs: Number of observations per period
            num_periods: Number of time periods
            num_features_per_group: Number of features per origin/destination group
            
        Returns:
            Spatial lag matrix
        """
        # Extract and reshape origin/destination variables into panel form
        X_o_panel = X_raw[:, 1:3].reshape(num_periods, num_obs, num_features_per_group).permute(1, 2, 0)
        X_d_panel = X_raw[:, 3:5].reshape(num_periods, num_obs, num_features_per_group).permute(1, 2, 0)

        # Reshape for 2D matrix multiplication
        X_o_flat = X_o_panel.reshape(num_obs, num_features_per_group * num_periods)
        X_d_flat = X_d_panel.reshape(num_obs, num_features_per_group * num_periods)

        # Perform matrix multiplication
        WoXo_flat = W_o @ X_o_flat
        WdXd_flat = W_d @ X_d_flat

        # Reshape back to panel form
        WoXo_panel = WoXo_flat.reshape(num_obs, num_features_per_group, num_periods)
        WdXd_panel = WdXd_flat.reshape(num_obs, num_features_per_group, num_periods)

        # Permute and flatten to final vector form
        WoXo_vec = WoXo_panel.permute(2, 0, 1).reshape(num_periods * num_obs, num_features_per_group)
        WdXd_vec = WdXd_panel.permute(2, 0, 1).reshape(num_periods * num_obs, num_features_per_group)

        return torch.cat([WoXo_vec, WdXd_vec], dim=1)


# Utility functions for model evaluation and comparison
def compare_models(results: Dict[str, Dict]) -> None:
    """
    Compare results from multiple models
    
    Args:
        results: Dictionary containing results from different models
    """
    print("\n" + "="*60)
    print("📊 模型比较结果")
    print("="*60)
    
    for model_name, result in results.items():
        if 'losses' in result and 'params' in result:
            final_loss = result['losses'][-1]
            num_params = len(result['params']['beta'])
            print(f"\n{model_name}:")
            print(f"  最终损失: {final_loss:.4f}")
            print(f"  参数数量: {num_params}")
            print(f"  Beta 参数: {result['params']['beta'][:5]}...")  # Show first 5 parameters


def save_model_results(results: Dict[str, Dict], filepath: str) -> None:
    """
    Save model results to file
    
    Args:
        results: Dictionary containing model results
        filepath: Output file path
    """
    torch.save(results, filepath)
    print(f"模型结果已保存到: {filepath}")


def load_model_results(filepath: str) -> Dict[str, Dict]:
    """
    Load model results from file
    
    Args:
        filepath: Input file path
        
    Returns:
        Dictionary containing model results
    """
    results = torch.load(filepath)
    print(f"模型结果已从 {filepath} 加载")
    return results
