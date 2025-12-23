"""
Stock Market Time Series Dataset - Scripts Package

Author: Molla Samser
Organization: RSK World
Designer & Tester: Rima Khatun
Website: https://rskworld.in/
Email: help@rskworld.in
Phone: +91 93305 39277
Address: Nutanhat, Mongolkote, Purba Burdwan, West Bengal, India, 713147
"""

__version__ = "1.0.0"
__author__ = "Molla Samser"
__email__ = "help@rskworld.in"
__website__ = "https://rskworld.in/"

# Import main classes for easy access
from .load_data import StockDataLoader
from .analyze import StockAnalyzer
from .forecast import StockForecaster
from .visualize import StockVisualizer
from .ml_models import StockMLModels, FeatureEngineering
from .backtesting import Backtester, MovingAverageCrossover, RSIStrategy, MACDStrategy
from .portfolio import PortfolioOptimizer
from .advanced_indicators import AdvancedIndicators

try:
    from .interactive_dashboard import InteractiveDashboard, create_multi_stock_comparison
except ImportError:
    # Plotly not installed
    pass

__all__ = [
    'StockDataLoader',
    'StockAnalyzer',
    'StockForecaster',
    'StockVisualizer',
    'StockMLModels',
    'FeatureEngineering',
    'Backtester',
    'MovingAverageCrossover',
    'RSIStrategy',
    'MACDStrategy',
    'PortfolioOptimizer',
    'AdvancedIndicators',
    'InteractiveDashboard',
    'create_multi_stock_comparison'
]

