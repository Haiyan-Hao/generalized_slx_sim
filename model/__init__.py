"""
Spatial Interaction Models Package

This package provides comprehensive implementations of spatial interaction models
extracted and organized from the Generalized_SIM_8_SLX.ipynb notebook.

Available Models:
- SIM: Basic Spatial Interaction Model
- SLX: Spatial Lag of X Model
- Generalized SLX: SLX model with learnable spatial weight matrices

Key Components:
- base_models: Core model classes and training framework
- sim_solver: SIM model implementation and solver
- slx_solver: SLX model implementation and solver  
- g_slx_solver: Generalized SLX model implementation and solver
- model_runner: Unified interface for running and comparing all models
- spring_festival_data_processor: Data preprocessing for real-world migration data
- data_utils: Utility functions for data analysis and visualization

Quick Start:
    from model import ModelRunner, train_sim_model, train_slx_model
    
    # Quick individual model training
    sim_solver = train_sim_model(data)
    
    # Or run all models with comparison
    runner = ModelRunner(data)
    runner.run_all_models()
"""

# Core model components
from .base_models import (
    BaseModel, LinearModel, ModelTrainer, DataPreprocessor,
    to_device, calculate_weight_matrices, create_adjacency_matrix_from_distance,
    compare_models, save_model_results, load_model_results
)

# Individual model solvers
from .sim_solver import SIMModel, SIMSolver, train_sim_model
from .slx_solver import SLXModel, SLXSolver, train_slx_model
from .g_slx_solver import GSLXSolver, train_g_slx_model

# Unified model runner
from .integrated_model_runner import IntegratedModelRunner

# Data processing utilities
from .spring_festival_data_processor import SpringFestivalDataProcessor
from .data_utils import (
    quick_load_spring_data, reshape_for_sim_model, create_time_features,
    analyze_migration_patterns, visualize_migration_data, prepare_for_model_training,
    export_to_csv
)

# Visualization utilities
from .weight_matrix_visualizer import (
    create_8nn_matrix, visualize_weight_matrices_comparison,
    visualize_weight_difference_heatmaps, load_and_visualize_model_comparison
)
from .od_matrix_visualizer import (
    ODMatrixAnalyzer, analyze_od_matrices
)

# Package metadata
__all__ = [
    # Base components
    'BaseModel', 'LinearModel', 'ModelTrainer', 'DataPreprocessor',
    'to_device', 'calculate_weight_matrices', 'create_adjacency_matrix_from_distance',
    'compare_models', 'save_model_results', 'load_model_results',
    
    # Model classes
    'SIMModel', 'SLXModel',
    
    # Solver classes
    'SIMSolver', 'SLXSolver', 'GSLXSolver',
    
    # Convenience functions
    'train_sim_model', 'train_slx_model', 'train_g_slx_model',
    
    # Unified runner
    'IntegratedModelRunner',
    
    # Data processing
    'SpringFestivalDataProcessor', 'quick_load_spring_data', 'reshape_for_sim_model',
    'create_time_features', 'analyze_migration_patterns', 'visualize_migration_data',
    'prepare_for_model_training', 'export_to_csv',
    
    # Visualization utilities
    'create_8nn_matrix', 'visualize_weight_matrices_comparison',
    'visualize_weight_difference_heatmaps', 'load_and_visualize_model_comparison',
    'ODMatrixAnalyzer', 'analyze_od_matrices'
]

def get_package_info():
    """
    Get information about the package
    
    Returns:
        Dictionary containing package information
    """
    return {
        'name': 'Spatial Interaction Models',
        'description': 'Comprehensive implementations of spatial interaction models for migration analysis',
        'models': ['SIM', 'SLX', 'Generalized SLX'],
        'features': [
            'Bayesian inference with Pyro',
            'GPU acceleration support',
            'Unified model comparison framework',
            'Real-world data processing utilities',
            'Comprehensive visualization tools'
        ]
    }

def print_package_info():
    """Print package information"""
    info = get_package_info()
    print(f"📦 {info['name']}")
    print(f"📝 {info['description']}")
    print(f"\n🔧 Available Models:")
    for model in info['models']:
        print(f"   - {model}")
    print(f"\n✨ Key Features:")
    for feature in info['features']:
        print(f"   - {feature}")

# Print welcome message when package is imported
print(f"📦 Spatial Interaction Models Package loaded successfully!")
print("💡 Use print_package_info() for detailed information")
print("🚀 Quick start: from model import IntegratedModelRunner")
