# Stock Market Time Series Dataset - Advanced Features

<!--
Author: Molla Samser
Organization: RSK World
Designer & Tester: Rima Khatun
Website: https://rskworld.in/
Email: help@rskworld.in
Phone: +91 93305 39277
Address: Nutanhat, Mongolkote, Purba Burdwan, West Bengal, India, 713147
-->

## 🚀 Advanced Features Overview

This dataset now includes **powerful advanced features** for professional traders, data scientists, and researchers!

---

## 1. 🤖 Machine Learning Models (`ml_models.py`)

### Features
- **LSTM Neural Networks** for time series prediction
- **Feature Engineering** with 20+ advanced features
- **Model Training & Evaluation** with comprehensive metrics
- **Future Price Prediction** capabilities
- **Fallback to Random Forest** if TensorFlow unavailable

### Quick Start
```python
from scripts.ml_models import StockMLModels, FeatureEngineering

# Initialize ML model
ml_model = StockMLModels('data/AAPL.csv')

# Train LSTM
results = ml_model.train_lstm(epochs=50, batch_size=32)

# Plot predictions
ml_model.plot_predictions(results)

# Predict future
future_forecast = ml_model.predict_future(days=30)
```

### Available Features
- LSTM with 3 layers + Dropout
- Custom sequence length
- Multiple input features (OHLCV + indicators)
- Training history visualization
- RMSE, MAE, R² metrics
- Future price forecasting

### Advanced Feature Engineering
```python
# Add 20+ technical features
df_enhanced = FeatureEngineering.add_technical_features(df)

# New features include:
# - Returns & Log Returns
# - Volatility (20 & 50 day)
# - Momentum indicators
# - Rate of Change (ROC)
# - Bollinger Bands
# - ATR, OBV, Price Position
# - Lag features (1, 3, 7, 14 days)
```

---

## 2. 📊 Backtesting Framework (`backtesting.py`)

### Features
- **Complete Backtesting Engine** with commission & slippage
- **Pre-built Strategies**: MA Crossover, RSI, MACD
- **Custom Strategy Development** support
- **Performance Metrics**: Sharpe Ratio, Max Drawdown, Win Rate
- **Strategy Comparison** tools

### Quick Start
```python
from scripts.backtesting import Backtester, MovingAverageCrossover, RSIStrategy, MACDStrategy

# Initialize backtester
backtester = Backtester('data/AAPL.csv', initial_capital=100000)

# Create strategies
strategies = [
    MovingAverageCrossover(short_window=20, long_window=50),
    RSIStrategy(oversold=30, overbought=70),
    MACDStrategy()
]

# Compare strategies
comparison = backtester.compare_strategies(strategies)

# Plot individual strategy
backtester.plot_results('MA_Crossover_20_50')
```

### Available Strategies
1. **Moving Average Crossover**: Classic trend-following
2. **RSI Strategy**: Mean-reversion based on oversold/overbought
3. **MACD Strategy**: Momentum-based crossover signals

### Performance Metrics
- Initial & Final Capital
- Total Return & CAGR
- Annualized Volatility
- Sharpe Ratio
- Maximum Drawdown
- Win Rate
- Total number of trades

### Create Custom Strategies
```python
from scripts.backtesting import TradingStrategy

class MyStrategy(TradingStrategy):
    def __init__(self):
        super().__init__("My Custom Strategy")
    
    def generate_signals(self, df):
        signals = pd.Series(0, index=df.index)
        # Your logic here
        signals[condition] = 1  # Buy
        signals[condition] = -1  # Sell
        return signals

# Test your strategy
my_strategy = MyStrategy()
results = backtester.run_backtest(my_strategy)
```

---

## 3. 💼 Portfolio Optimization (`portfolio.py`)

### Features
- **Modern Portfolio Theory** implementation
- **Efficient Frontier** generation
- **Maximum Sharpe Ratio** optimization
- **Minimum Volatility** optimization
- **Monte Carlo Simulation** for risk analysis
- **Correlation Analysis**

### Quick Start
```python
from scripts.portfolio import PortfolioOptimizer

# Initialize with multiple stocks
stock_paths = [
    'data/AAPL.csv',
    'data/GOOGL.csv',
    'data/MSFT.csv',
    'data/AMZN.csv',
    'data/TSLA.csv'
]

optimizer = PortfolioOptimizer(stock_paths)

# Find optimal portfolio (max Sharpe ratio)
optimal = optimizer.optimize_max_sharpe()

print(f"Optimal Weights: {optimal['weights']}")
print(f"Expected Return: {optimal['return']:.2%}")
print(f"Sharpe Ratio: {optimal['sharpe_ratio']:.4f}")

# Plot efficient frontier
optimizer.plot_efficient_frontier()

# Run Monte Carlo simulation
optimizer.plot_monte_carlo(optimal['weights'], days=252, simulations=1000)
```

### Optimization Methods
1. **Maximum Sharpe Ratio**: Best risk-adjusted returns
2. **Minimum Volatility**: Lowest risk portfolio
3. **Efficient Frontier**: Risk-return tradeoff visualization
4. **Monte Carlo**: Probabilistic future scenarios

### Features
- 5,000 portfolio simulations
- Risk-return visualization
- Correlation heatmaps
- Value at Risk (VaR) calculation
- Best/worst case scenarios

---

## 4. 📈 Interactive Dashboards (`interactive_dashboard.py`)

### Features
- **Interactive Candlestick Charts** with Plotly
- **Technical Indicators Dashboard** (4-panel view)
- **Returns Analysis** with distributions
- **Volume Profile** analysis
- **Multi-Stock Comparison** tools

### Quick Start
```python
from scripts.interactive_dashboard import InteractiveDashboard, create_multi_stock_comparison

# Create interactive dashboard
dashboard = InteractiveDashboard('data/AAPL.csv')

# Interactive candlestick chart
dashboard.create_candlestick_chart()

# Complete technical dashboard
dashboard.create_technical_indicators_dashboard()

# Returns analysis
dashboard.create_returns_analysis()

# Volume profile
dashboard.create_volume_profile()

# Compare multiple stocks
create_multi_stock_comparison([
    'data/AAPL.csv',
    'data/GOOGL.csv',
    'data/MSFT.csv'
], normalize=True)
```

### Interactive Features
- Zoom & Pan
- Hover tooltips with data
- Toggle series visibility
- Export to PNG
- Responsive design
- Real-time updates (with streaming data)

### Dashboard Types
1. **Candlestick Chart**: OHLC + Moving Averages
2. **Technical Dashboard**: 4-panel (Price, Volume, RSI, MACD)
3. **Returns Analysis**: Daily returns, cumulative, distribution
4. **Volume Profile**: Price levels with volume
5. **Multi-Stock**: Normalized comparison

---

## 5. 📊 Advanced Technical Indicators (`advanced_indicators.py`)

### Features
- **10+ Advanced Indicators** beyond basic MA/RSI/MACD
- **Complete Implementation** ready to use
- **Customizable Parameters**
- **Ichimoku Cloud** for trend analysis

### Available Indicators

#### 1. **Bollinger Bands**
- Upper, Middle, Lower bands
- Band width
- %B (price position)

#### 2. **Average True Range (ATR)**
- Volatility measurement
- 14-period default

#### 3. **Stochastic Oscillator**
- %K and %D lines
- Overbought/oversold detection

#### 4. **Commodity Channel Index (CCI)**
- Mean reversion indicator
- +100/-100 thresholds

#### 5. **On-Balance Volume (OBV)**
- Volume-based momentum
- Cumulative indicator

#### 6. **Money Flow Index (MFI)**
- Volume-weighted RSI
- 14-period calculation

#### 7. **Williams %R**
- Momentum indicator
- -20/-80 levels

#### 8. **Parabolic SAR**
- Trend-following stop and reverse
- Acceleration factor based

#### 9. **Ichimoku Cloud**
- Tenkan-sen (Conversion Line)
- Kijun-sen (Base Line)
- Senkou Span A & B (Cloud)
- Chikou Span (Lagging)

### Quick Start
```python
from scripts.advanced_indicators import AdvancedIndicators

# Load data
df = pd.read_csv('data/AAPL.csv', parse_dates=['Date'], index_col='Date')

# Add all indicators at once
df_enhanced = AdvancedIndicators.add_all_indicators(df)

# Or add individually
df = AdvancedIndicators.bollinger_bands(df, window=20, num_std=2)
df['ATR'] = AdvancedIndicators.average_true_range(df, window=14)
df['Stoch_K'], df['Stoch_D'] = AdvancedIndicators.stochastic_oscillator(df)
df['CCI'] = AdvancedIndicators.commodity_channel_index(df)
df = AdvancedIndicators.ichimoku_cloud(df)

# Save enhanced dataset
df_enhanced.to_csv('data/AAPL_enhanced.csv')
```

---

## 6. 📓 Jupyter Notebook Tutorial

### Location: `tutorials/getting_started.ipynb`

### Topics Covered
1. Setup and Data Loading
2. Basic Data Exploration
3. Price Visualization
4. Technical Indicator Analysis
5. Using Analysis Module
6. Time Series Forecasting
7. Comparing Multiple Stocks
8. Correlation Analysis
9. Portfolio Optimization
10. Backtesting Trading Strategies

### How to Use
```bash
# Install Jupyter
pip install jupyter

# Navigate to tutorials directory
cd tutorials

# Launch Jupyter
jupyter notebook getting_started.ipynb
```

---

## 🎯 Complete Feature Matrix

| Feature | Basic | Advanced | Description |
|---------|-------|----------|-------------|
| **Data Loading** | ✅ | ✅ | CSV with OHLCV + indicators |
| **Basic Analysis** | ✅ | ✅ | Statistics, returns, volatility |
| **Visualization** | ✅ | ✅ | Matplotlib & Seaborn charts |
| **Technical Indicators** | ✅ | ✅ | MA, RSI, MACD + 10 more |
| **Forecasting** | ✅ | ✅ | SMA, ES, ARIMA |
| **LSTM Models** | ❌ | ✅ | Deep learning prediction |
| **Backtesting** | ❌ | ✅ | Complete framework |
| **Portfolio Optimization** | ❌ | ✅ | MPT, efficient frontier |
| **Interactive Dashboards** | ❌ | ✅ | Plotly visualizations |
| **Monte Carlo** | ❌ | ✅ | Risk simulations |
| **Feature Engineering** | ❌ | ✅ | 20+ automated features |
| **Jupyter Tutorials** | ❌ | ✅ | Complete walkthrough |

---

## 💻 Installation

### Basic Installation
```bash
pip install -r requirements.txt
```

### For Deep Learning (LSTM)
```bash
pip install tensorflow>=2.13.0 keras>=2.13.0
```

### For Interactive Dashboards
```bash
pip install plotly>=5.14.0 dash>=2.11.0
```

### Complete Installation
```bash
# All features at once
pip install pandas numpy matplotlib seaborn scikit-learn \
    tensorflow keras statsmodels prophet plotly dash \
    jupyter notebook scipy tqdm
```

---

## 📚 Usage Examples

### 1. Complete Analysis Pipeline
```python
# Load data
from scripts.load_data import StockDataLoader
loader = StockDataLoader()
aapl = loader.load_stock('AAPL')

# Analyze
from scripts.analyze import StockAnalyzer
analyzer = StockAnalyzer('data/AAPL.csv')
analyzer.summary_statistics()
analyzer.plot_price_history()

# Forecast
from scripts.forecast import StockForecaster
forecaster = StockForecaster('data/AAPL.csv')
forecast = forecaster.exponential_smoothing_forecast(days=30)

# ML Prediction
from scripts.ml_models import StockMLModels
ml_model = StockMLModels('data/AAPL.csv')
results = ml_model.train_lstm(epochs=50)

# Backtest Strategy
from scripts.backtesting import Backtester, MovingAverageCrossover
backtester = Backtester('data/AAPL.csv')
strategy = MovingAverageCrossover(20, 50)
results = backtester.run_backtest(strategy)

# Portfolio Optimization
from scripts.portfolio import PortfolioOptimizer
optimizer = PortfolioOptimizer(['data/AAPL.csv', 'data/GOOGL.csv'])
optimal = optimizer.optimize_max_sharpe()
```

### 2. Advanced Indicators
```python
from scripts.advanced_indicators import AdvancedIndicators

df = pd.read_csv('data/AAPL.csv')
df = AdvancedIndicators.add_all_indicators(df)

# Now df has 30+ columns with all indicators!
```

### 3. Interactive Dashboard
```python
from scripts.interactive_dashboard import InteractiveDashboard

dashboard = InteractiveDashboard('data/AAPL.csv')
dashboard.create_technical_indicators_dashboard()
```

---

## 🎓 Learning Resources

1. **Getting Started Notebook**: `tutorials/getting_started.ipynb`
2. **README.md**: Complete documentation
3. **Script Documentation**: Docstrings in all modules
4. **Example Usage**: Run any script with `python scripts/filename.py`

---

## 🔧 System Requirements

- **Python**: 3.8+
- **RAM**: 4GB minimum (8GB recommended for ML)
- **Storage**: 500MB for dataset + dependencies
- **GPU**: Optional (speeds up LSTM training)

---

## 📞 Support & Contact

**Author:** Molla Samser  
**Organization:** RSK World  
**Designer & Tester:** Rima Khatun  
**Website:** [https://rskworld.in/](https://rskworld.in/)  
**Email:** help@rskworld.in  
**Phone:** +91 93305 39277  
**Address:** Nutanhat, Mongolkote, Purba Burdwan, West Bengal, India, 713147

---

## 🌟 What's Next?

We're constantly improving! Planned features:
- Real-time data integration
- More ML models (GRU, Transformer)
- Sentiment analysis
- Options data
- Web API
- Mobile app

Stay tuned at [rskworld.in](https://rskworld.in/)!

---

© 2024 RSK World. All rights reserved.

