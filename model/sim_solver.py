"""
SIM (Spatial Interaction Model) Solver

This module implements the basic Spatial Interaction Model, which is the baseline model
for spatial flow analysis. The SIM model estimates the relationship between origin-destination
flows and explanatory variables without spatial dependencies.

Model Specification:
y = α + X_o β_o + X_d β_d + γ g + ε

Where:
- y: migration flows
- α: intercept
- X_o: origin characteristics
- X_d: destination characteristics  
- g: distance/gravity variables
- ε: error term
"""

import torch
import pyro
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings

from base_models import LinearModel, ModelTrainer, DataPreprocessor, to_device
from model_utils import (
    ModelResultsPrinter, ModelPlotter, ModelEvaluator, 
    ModelSaver, ParameterSummarizer,
    print_training_header, print_data_info, print_training_completion
)


class SIMModel(LinearModel):
    """
    Spatial Interaction Model (baseline model)
    
    This is the most basic spatial interaction model that estimates the relationship
    between flows and explanatory variables without considering spatial dependencies.
    """
    
    def __init__(self):
        """Initialize SIM model"""
        super().__init__("SIM")
    
    def get_model_info(self) -> Dict:
        """
        Get information about the model
        
        Returns:
            Dictionary containing model information
        """
        return {
            'name': self.model_name,
            'type': 'Linear Regression',
            'description': 'Basic spatial interaction model without spatial dependencies',
            'equation': 'y = α + X_o β_o + X_d β_d + γ g + ε',
            'parameters': ['intercept', 'origin_effects', 'destination_effects', 'distance_effect']
        }


class SIMSolver:
    """
    Comprehensive solver for SIM model with utilities for training, evaluation, and visualization
    """
    
    def __init__(self, device: str = 'cpu'):
        """
        Initialize SIM solver
        
        Args:
            device: Computing device ('cpu', 'cuda', 'mps')
        """
        self.device = torch.device(device)
        self.model = SIMModel()
        self.trainer = None
        self.results = {}
        
    def prepare_data(self, raw_data: Dict) -> Dict:
        """
        Prepare data for SIM model training
        
        Args:
            raw_data: Raw data dictionary containing migration flows and explanatory variables
            
        Returns:
            Prepared data dictionary for SIM model
        """
        print("🔄 Preparing SIM model data...")
        
        # Use DataPreprocessor to prepare SIM data
        prepared_data = DataPreprocessor.prepare_sim_data(raw_data)
        
        # Move to device
        prepared_data = to_device(prepared_data, self.device)
        
        print_data_info(prepared_data)
        
        return prepared_data
    
    def train(self, data: Dict, lr: float = 0.01, num_iterations: int = 4000, 
              verbose: bool = True) -> Tuple[List[float], Dict]:
        """
        Train the SIM model
        
        Args:
            data: Prepared training data
            lr: Learning rate
            num_iterations: Number of training iterations
            verbose: Whether to print training progress
            
        Returns:
            (losses, trained_params): Training losses and model parameters
        """
        print_training_header("SIM", lr, num_iterations, str(self.device))
        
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
            'device': self.device
        }
        
        print_training_completion("SIM")
        ModelResultsPrinter.print_sim_results(trained_params)
        
        return losses, trained_params
    
    # Method removed - now using ModelResultsPrinter.print_sim_results()
    
    def predict(self, X_test: torch.Tensor) -> torch.Tensor:
        """
        Make predictions using trained model
        
        Args:
            X_test: Test features
            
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
        
        ModelResultsPrinter.print_evaluation_results(metrics, "SIM")
        
        return metrics
    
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
        plt.plot(losses, 'b-', linewidth=2, alpha=0.8)
        plt.title('SIM Model Training Progress', fontsize=14, fontweight='bold')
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
    
    def plot_predictions_vs_actual(self, X_test: torch.Tensor, y_test: torch.Tensor, 
                                 save_path: Optional[str] = None):
        """
        Plot predicted vs actual values
        
        Args:
            X_test: Test features
            y_test: Test targets
            save_path: Path to save the plot (optional)
        """
        y_pred = self.predict(X_test).cpu().numpy()
        y_test_np = y_test.cpu().numpy()
        
        plt.figure(figsize=(10, 8))
        
        # Scatter plot
        plt.scatter(y_test_np, y_pred, alpha=0.6, s=30)
        
        # Perfect prediction line
        min_val = min(y_test_np.min(), y_pred.min())
        max_val = max(y_test_np.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        # Calculate R²
        r2 = np.corrcoef(y_test_np, y_pred)[0, 1] ** 2
        
        plt.xlabel('Actual Values', fontsize=12)
        plt.ylabel('Predicted Values', fontsize=12)
        plt.title(f'SIM Model: Predicted vs Actual (R² = {r2:.4f})', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"预测对比图已保存到: {save_path}")
        
        plt.show()
    
    def plot_residuals(self, X_test: torch.Tensor, y_test: torch.Tensor, 
                      save_path: Optional[str] = None):
        """
        Plot residuals analysis
        
        Args:
            X_test: Test features
            y_test: Test targets
            save_path: Path to save the plot (optional)
        """
        y_pred = self.predict(X_test).cpu().numpy()
        y_test_np = y_test.cpu().numpy()
        residuals = y_test_np - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Residuals vs Predicted
        axes[0].scatter(y_pred, residuals, alpha=0.6, s=30)
        axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0].set_xlabel('Predicted Values')
        axes[0].set_ylabel('Residuals')
        axes[0].set_title('Residuals vs Predicted')
        axes[0].grid(True, alpha=0.3)
        
        # Residuals histogram
        axes[1].hist(residuals, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        axes[1].set_xlabel('Residuals')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Residuals Distribution')
        axes[1].grid(True, alpha=0.3)
        
        plt.suptitle('SIM Model Residuals Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"残差分析图已保存到: {save_path}")
        
        plt.show()
    
    def save_results(self, filepath: str):
        """
        Save training results to file
        
        Args:
            filepath: Output file path
        """
        if self.results is None:
            raise ValueError("没有可保存的结果，请先训练模型")
        
        torch.save(self.results, filepath)
        print(f"SIM模型结果已保存到: {filepath}")
    
    def load_results(self, filepath: str):
        """
        Load training results from file
        
        Args:
            filepath: Input file path
        """
        self.results = torch.load(filepath, map_location=self.device)
        self.model = self.results['model']
        self.trainer = self.results['trainer']
        print(f"SIM模型结果已从 {filepath} 加载")
    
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
        
        param_names = ['Intercept', 'Origin_PCGDP', 'Origin_Pop', 'Dest_PCGDP', 'Dest_Pop', 'Distance']
        
        summary = {
            'parameter_names': param_names,
            'estimates': beta.cpu().numpy().tolist(),
            'model_info': self.model.get_model_info()
        }
        
        if 'sigma_loc' in params:
            summary['sigma'] = params['sigma_loc'].item()
        
        return summary


# Convenience function for quick SIM model training
def train_sim_model(data: Dict, lr: float = 0.01, num_iterations: int = 4000, 
                   device: str = 'cpu', verbose: bool = True) -> SIMSolver:
    """
    Convenience function to quickly train a SIM model
    
    Args:
        data: Raw data dictionary
        lr: Learning rate
        num_iterations: Number of training iterations
        device: Computing device
        verbose: Whether to print progress
        
    Returns:
        Trained SIMSolver instance
    """
    solver = SIMSolver(device=device)
    prepared_data = solver.prepare_data(data)
    solver.train(prepared_data, lr=lr, num_iterations=num_iterations, verbose=verbose)
    return solver
