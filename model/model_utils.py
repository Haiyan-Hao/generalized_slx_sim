#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model Utilities Module

This module contains common utilities, printing functions, and visualization tools
shared across SIM, SLX, and G-SLX models. All output messages are in English.

Functions:
- Parameter printing and formatting
- Training progress visualization
- Model evaluation and metrics
- Results saving and loading
- Common plotting utilities
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import warnings
import json
import os


class ModelResultsPrinter:
    """Utility class for printing model results in a consistent format"""
    
    @staticmethod
    def print_training_header(model_name: str, lr: float, num_iterations: int, device: str):
        """Print training header information"""
        print(f"\n{'='*60}")
        print(f"🚀 Training {model_name} Model")
        print(f"Learning Rate: {lr}, Iterations: {num_iterations}")
        print(f"Device: {device}")
        print(f"{'='*60}")
    
    @staticmethod
    def print_data_info(data: Dict):
        """Print data preparation information"""
        print("🔄 Preparing model data...")
        print(f"✅ Data preparation completed:")
        print(f"   Observations: {data['y'].shape[0]}")
        print(f"   Features: {data['X'].shape[1]}")
        print(f"   Regions: {data['num_regions']}")
        print(f"   Time periods: {data['num_periods']}")
    
    @staticmethod
    def print_training_completion(model_name: str):
        """Print training completion message"""
        print(f"\n✅ {model_name} model training completed!")
    
    @staticmethod
    def print_sim_results(params: Dict):
        """Print SIM model parameter estimation results"""
        # Handle both beta_loc (G-SLX style) and beta (SIM style) keys
        if 'beta_loc' in params:
            beta = params['beta_loc']
        elif 'beta' in params:
            beta = params['beta']
        else:
            print("Error: No beta parameters found in results")
            return
            
        print(f"\n📊 SIM Model Parameter Estimation Results:")
        print(f"   Intercept (α): {beta[0].item():.4f}")
        print(f"   Origin PCGDP (β_o1): {beta[1].item():.4f}")
        print(f"   Origin Population (β_o2): {beta[2].item():.4f}")
        print(f"   Destination PCGDP (β_d1): {beta[3].item():.4f}")
        print(f"   Destination Population (β_d2): {beta[4].item():.4f}")
        print(f"   Distance (γ): {beta[5].item():.4f}")
        
        # Handle both sigma_loc and sigma keys
        if 'sigma_loc' in params:
            print(f"   Error Standard Deviation (σ): {params['sigma_loc'].item():.4f}")
        elif 'sigma' in params:
            print(f"   Error Standard Deviation (σ): {params['sigma'].item():.4f}")
    
    @staticmethod
    def print_slx_results(params: Dict):
        """Print SLX model parameter estimation results"""
        # Handle both beta_loc (G-SLX style) and beta (SLX style) keys
        if 'beta_loc' in params:
            beta = params['beta_loc']
        elif 'beta' in params:
            beta = params['beta']
        else:
            print("Error: No beta parameters found in results")
            return
            
        print(f"\n📊 SLX Model Parameter Estimation Results:")
        print(f"   Intercept (α): {beta[0].item():.4f}")
        print(f"   Origin PCGDP (β_o1): {beta[1].item():.4f}")
        print(f"   Origin Population (β_o2): {beta[2].item():.4f}")
        print(f"   Destination PCGDP (β_d1): {beta[3].item():.4f}")
        print(f"   Destination Population (β_d2): {beta[4].item():.4f}")
        print(f"   Origin Spatial Lag PCGDP (θ_o1): {beta[5].item():.4f}")
        print(f"   Origin Spatial Lag Population (θ_o2): {beta[6].item():.4f}")
        print(f"   Destination Spatial Lag PCGDP (θ_d1): {beta[7].item():.4f}")
        print(f"   Destination Spatial Lag Population (θ_d2): {beta[8].item():.4f}")
        print(f"   Distance (γ): {beta[9].item():.4f}")
        
        # Handle both sigma_loc and sigma keys
        if 'sigma_loc' in params:
            print(f"   Error Standard Deviation (σ): {params['sigma_loc'].item():.4f}")
        elif 'sigma' in params:
            print(f"   Error Standard Deviation (σ): {params['sigma'].item():.4f}")
    
    @staticmethod
    def print_gslx_results(params: Dict):
        """Print G-SLX model parameter estimation results"""
        # Handle both beta_loc (G-SLX style) and beta (other styles) keys
        if 'beta_loc' in params:
            beta = params['beta_loc']
        elif 'beta' in params:
            beta = params['beta']
        else:
            print("Error: No beta parameters found in results")
            return
            
        print(f"\n📊 G-SLX Model Parameter Estimation Results:")
        print(f"   Intercept (α): {beta[0].item():.4f}")
        print(f"   Origin PCGDP (β_o1): {beta[1].item():.4f}")
        print(f"   Origin Population (β_o2): {beta[2].item():.4f}")
        print(f"   Destination PCGDP (β_d1): {beta[3].item():.4f}")
        print(f"   Destination Population (β_d2): {beta[4].item():.4f}")
        print(f"   Spatial Lag Origin PCGDP (θ_o1): {beta[5].item():.4f}")
        print(f"   Spatial Lag Origin Population (θ_o2): {beta[6].item():.4f}")
        print(f"   Spatial Lag Destination PCGDP (θ_d1): {beta[7].item():.4f}")
        print(f"   Spatial Lag Destination Population (θ_d2): {beta[8].item():.4f}")
        print(f"   Distance (γ): {beta[9].item():.4f}")
        
        # Handle both sigma_loc and sigma keys
        if 'sigma_loc' in params:
            print(f"   Error Standard Deviation (σ): {params['sigma_loc'].item():.4f}")
        elif 'sigma' in params:
            print(f"   Error Standard Deviation (σ): {params['sigma'].item():.4f}")
        
        if 'W1' in params and 'W2' in params:
            print(f"\n📊 Learned Spatial Weight Matrices:")
            print(f"   W1 shape: {params['W1'].shape}")
            print(f"   W2 shape: {params['W2'].shape}")
    
    @staticmethod
    def print_evaluation_results(metrics: Dict, model_name: str):
        """Print model evaluation results"""
        print(f"\n📈 {model_name} Model Evaluation Results:")
        print(f"   Mean Squared Error (MSE): {metrics['mse']:.4f}")
        print(f"   Root Mean Squared Error (RMSE): {metrics['rmse']:.4f}")
        print(f"   Mean Absolute Error (MAE): {metrics['mae']:.4f}")
        print(f"   R-squared (R²): {metrics['r2']:.4f}")


class ModelPlotter:
    """Utility class for common plotting functions"""
    
    @staticmethod
    def plot_training_progress(losses: List[float], model_name: str, save_path: Optional[str] = None):
        """
        Plot training loss over iterations
        
        Args:
            losses: List of loss values
            model_name: Name of the model
            save_path: Path to save the plot (optional)
        """
        plt.figure(figsize=(10, 6))
        plt.plot(losses, 'b-', linewidth=2)
        plt.title(f'{model_name} Model Training Progress', fontsize=14, fontweight='bold')
        plt.xlabel('Iteration', fontsize=12)
        plt.ylabel('Loss (ELBO)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training progress plot saved to: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_predictions_vs_actual(y_pred: torch.Tensor, y_true: torch.Tensor, 
                                 model_name: str, save_path: Optional[str] = None):
        """
        Plot predicted vs actual values
        
        Args:
            y_pred: Predicted values
            y_true: Actual values
            model_name: Name of the model
            save_path: Path to save the plot (optional)
        """
        y_pred_np = y_pred.detach().cpu().numpy()
        y_true_np = y_true.detach().cpu().numpy()
        
        plt.figure(figsize=(8, 8))
        plt.scatter(y_true_np, y_pred_np, alpha=0.6, s=20)
        
        # Perfect prediction line
        min_val = min(y_true_np.min(), y_pred_np.min())
        max_val = max(y_true_np.max(), y_pred_np.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        plt.xlabel('Actual Values', fontsize=12)
        plt.ylabel('Predicted Values', fontsize=12)
        plt.title(f'{model_name} Model: Predicted vs Actual Values', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Prediction comparison plot saved to: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_residuals(y_pred: torch.Tensor, y_true: torch.Tensor, 
                      model_name: str, save_path: Optional[str] = None):
        """
        Plot residuals analysis
        
        Args:
            y_pred: Predicted values
            y_true: Actual values
            model_name: Name of the model
            save_path: Path to save the plot (optional)
        """
        residuals = (y_true - y_pred).detach().cpu().numpy()
        y_pred_np = y_pred.detach().cpu().numpy()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Residuals vs Predicted
        ax1.scatter(y_pred_np, residuals, alpha=0.6, s=20)
        ax1.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax1.set_xlabel('Predicted Values', fontsize=12)
        ax1.set_ylabel('Residuals', fontsize=12)
        ax1.set_title(f'{model_name}: Residuals vs Predicted', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Residuals histogram
        ax2.hist(residuals, bins=30, alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Residuals', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.set_title(f'{model_name}: Residuals Distribution', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Residuals analysis plot saved to: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_spatial_weights(weight_matrix: torch.Tensor, title: str = "Spatial Weight Matrix", 
                           save_path: Optional[str] = None):
        """
        Visualize spatial weight matrix
        
        Args:
            weight_matrix: Spatial weight matrix to visualize
            title: Plot title
            save_path: Path to save the plot (optional)
        """
        W_np = weight_matrix.detach().cpu().numpy()
        
        plt.figure(figsize=(10, 8))
        im = plt.imshow(W_np, cmap='viridis', aspect='auto')
        plt.colorbar(im, label='Weight Value')
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Destination Region', fontsize=12)
        plt.ylabel('Origin Region', fontsize=12)
        
        # Add value annotations for small matrices
        if W_np.shape[0] <= 10:
            for i in range(W_np.shape[0]):
                for j in range(W_np.shape[1]):
                    plt.text(j, i, f'{W_np[i, j]:.3f}', 
                           ha='center', va='center', color='white' if W_np[i, j] > 0.5 else 'black')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Spatial weights plot saved to: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_coefficient_comparison(models_params: Dict[str, Dict], 
                                  coefficient_names: List[str],
                                  save_path: Optional[str] = None):
        """
        Plot comparison of coefficients across models
        
        Args:
            models_params: Dictionary with model names as keys and parameter dicts as values
            coefficient_names: List of coefficient names to compare
            save_path: Path to save the plot (optional)
        """
        n_coeffs = len(coefficient_names)
        model_names = list(models_params.keys())
        n_models = len(model_names)
        
        # Extract coefficient values
        coeff_values = []
        for model_name in model_names:
            beta = models_params[model_name]['beta_loc']
            values = [beta[i].item() for i in range(min(n_coeffs, len(beta)))]
            coeff_values.append(values)
        
        # Create grouped bar plot
        x = np.arange(n_coeffs)
        width = 0.8 / n_models
        
        plt.figure(figsize=(12, 8))
        for i, (model_name, values) in enumerate(zip(model_names, coeff_values)):
            plt.bar(x + i * width, values, width, label=model_name, alpha=0.8)
        
        plt.xlabel('Coefficients', fontsize=12)
        plt.ylabel('Coefficient Values', fontsize=12)
        plt.title('Model Coefficient Comparison', fontsize=14, fontweight='bold')
        plt.xticks(x + width * (n_models - 1) / 2, coefficient_names, rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Coefficient comparison plot saved to: {save_path}")
        
        plt.show()


class ModelEvaluator:
    """Utility class for model evaluation metrics"""
    
    @staticmethod
    def calculate_metrics(y_pred: torch.Tensor, y_true: torch.Tensor) -> Dict[str, float]:
        """
        Calculate common evaluation metrics
        
        Args:
            y_pred: Predicted values
            y_true: Actual values
            
        Returns:
            Dictionary containing evaluation metrics
        """
        with torch.no_grad():
            mse = torch.mean((y_pred - y_true) ** 2).item()
            rmse = torch.sqrt(torch.mean((y_pred - y_true) ** 2)).item()
            mae = torch.mean(torch.abs(y_pred - y_true)).item()
            
            # R-squared
            ss_res = torch.sum((y_true - y_pred) ** 2)
            ss_tot = torch.sum((y_true - torch.mean(y_true)) ** 2)
            r2 = (1 - ss_res / ss_tot).item()
            
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }


class ModelSaver:
    """Utility class for saving and loading model results"""
    
    @staticmethod
    def save_results(results: Dict, filepath: str, model_name: str):
        """
        Save model results to file
        
        Args:
            results: Model results dictionary
            filepath: Output file path
            model_name: Name of the model
        """
        # Convert tensors to lists for JSON serialization
        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, torch.Tensor):
                serializable_results[key] = value.detach().cpu().tolist()
            elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], torch.Tensor):
                serializable_results[key] = [v.detach().cpu().tolist() for v in value]
            else:
                serializable_results[key] = value
        
        # Add metadata
        serializable_results['model_type'] = model_name
        
        # Add timestamp
        from datetime import datetime
        serializable_results['save_timestamp'] = str(datetime.now())
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"{model_name} model results saved to: {filepath}")
    
    @staticmethod
    def load_results(filepath: str, device: str = 'cpu') -> Dict:
        """
        Load model results from file
        
        Args:
            filepath: Input file path
            device: Device to load tensors to
            
        Returns:
            Dictionary containing loaded results
        """
        with open(filepath, 'r') as f:
            results = json.load(f)
        
        # Convert lists back to tensors
        tensor_keys = ['beta_loc', 'sigma_loc', 'losses']
        for key in tensor_keys:
            if key in results:
                results[key] = torch.tensor(results[key], device=device)
        
        model_name = results.get('model_type', 'Unknown')
        print(f"{model_name} model results loaded from {filepath}")
        
        return results


class ParameterSummarizer:
    """Utility class for parameter summary and analysis"""
    
    @staticmethod
    def get_parameter_summary(params: Dict, model_name: str) -> Dict:
        """
        Get a summary of model parameters
        
        Args:
            params: Model parameters dictionary
            model_name: Name of the model
            
        Returns:
            Dictionary containing parameter summary
        """
        summary = {
            'model_name': model_name,
            'parameter_count': 0,
            'parameters': {}
        }
        
        for key, value in params.items():
            if isinstance(value, torch.Tensor):
                summary['parameters'][key] = {
                    'shape': list(value.shape),
                    'mean': value.mean().item(),
                    'std': value.std().item(),
                    'min': value.min().item(),
                    'max': value.max().item()
                }
                summary['parameter_count'] += value.numel()
        
        return summary
    
    @staticmethod
    def print_parameter_summary(summary: Dict):
        """Print parameter summary in a readable format"""
        print(f"\n📋 {summary['model_name']} Model Parameter Summary:")
        print(f"   Total parameters: {summary['parameter_count']}")
        
        for param_name, stats in summary['parameters'].items():
            print(f"   {param_name}:")
            print(f"     Shape: {stats['shape']}")
            print(f"     Mean: {stats['mean']:.4f}, Std: {stats['std']:.4f}")
            print(f"     Range: [{stats['min']:.4f}, {stats['max']:.4f}]")


# Convenience functions for backward compatibility
def print_training_header(model_name: str, lr: float, num_iterations: int, device: str):
    """Convenience function for printing training header"""
    ModelResultsPrinter.print_training_header(model_name, lr, num_iterations, device)

def print_data_info(data: Dict):
    """Convenience function for printing data info"""
    ModelResultsPrinter.print_data_info(data)

def print_training_completion(model_name: str):
    """Convenience function for printing training completion"""
    ModelResultsPrinter.print_training_completion(model_name)

def plot_training_progress(losses: List[float], model_name: str, save_path: Optional[str] = None):
    """Convenience function for plotting training progress"""
    ModelPlotter.plot_training_progress(losses, model_name, save_path)

def calculate_metrics(y_pred: torch.Tensor, y_true: torch.Tensor) -> Dict[str, float]:
    """Convenience function for calculating metrics"""
    return ModelEvaluator.calculate_metrics(y_pred, y_true)
