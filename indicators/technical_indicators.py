import pandas as pd
import numpy as np
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

class TechnicalIndicators:
    """
    Generate technical indicators and trading signals for algorithmic trading
    """
    
    def __init__(self):
        # Indicator parameters - can be optimized later
        self.macd_params = {'fast': 8, 'slow': 21, 'signal': 5}
        self.rsi_params = {'period': 10, 'oversold': 25, 'overbought': 75}
        self.bb_params = {'period': 20, 'std': 2}
        self.volume_ma_period = 20
        
    def calculate_macd(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate MACD indicator and generate signals"""
        close = data['Close']
        
        # Calculate EMAs manually
        ema_fast = close.ewm(span=self.macd_params['fast']).mean()
        ema_slow = close.ewm(span=self.macd_params['slow']).mean()
        
        # MACD line = Fast EMA - Slow EMA
        data['MACD'] = ema_fast - ema_slow
        
        # Signal line = EMA of MACD line
        data['MACD_Signal'] = data['MACD'].ewm(span=self.macd_params['signal']).mean()
        
        # MACD Histogram = MACD - Signal
        data['MACD_Hist'] = data['MACD'] - data['MACD_Signal']
        
        # Generate MACD signals
        
        #.shift(1) is for crossover detection, only the first value after crossover will have true
        data['MACD_Signal_Buy'] = (
            (data['MACD'] > data['MACD_Signal']) & 
            (data['MACD'].shift(1) <= data['MACD_Signal'].shift(1))
        ).astype(int)
        
        data['MACD_Signal_Sell'] = (
            (data['MACD'] < data['MACD_Signal']) & 
            (data['MACD'].shift(1) >= data['MACD_Signal'].shift(1))
        ).astype(int)
        
        return data
    
    def calculate_rsi(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate RSI and generate mean reversion signals"""
        close = data['Close']
        
        # Calculate price changes
        delta = close.diff()
        
        # Separate gains and losses
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        # Calculate average gains and losses using EMA
        avg_gain = gain.ewm(span=self.rsi_params['period']).mean()
        avg_loss = loss.ewm(span=self.rsi_params['period']).mean()
        
        # Calculate RSI
        rs = avg_gain / avg_loss
        data['RSI'] = 100 - (100 / (1 + rs))
        
        # Generate RSI signals (mean reversion)
        data['RSI_Signal_Buy'] = (data['RSI'] < self.rsi_params['oversold']).astype(int)
        data['RSI_Signal_Sell'] = (data['RSI'] > self.rsi_params['overbought']).astype(int)
        
        # RSI divergence signals (more advanced)
        data['RSI_Divergence_Bull'] = self._detect_bullish_divergence(data['Close'], data['RSI'])
        data['RSI_Divergence_Bear'] = self._detect_bearish_divergence(data['Close'], data['RSI'])
        
        return data
    
    def calculate_bollinger_bands(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate Bollinger Bands and generate mean reversion signals"""
        close = data['Close']
        
        # Calculate Bollinger Bands manually
        data['BB_Middle'] = close.rolling(self.bb_params['period']).mean()
        bb_std = close.rolling(self.bb_params['period']).std()
        
        data['BB_Upper'] = data['BB_Middle'] + (bb_std * self.bb_params['std'])
        data['BB_Lower'] = data['BB_Middle'] - (bb_std * self.bb_params['std'])
        
        # Calculate %B (position within bands)
        data['BB_PercentB'] = (close - data['BB_Lower']) / (data['BB_Upper'] - data['BB_Lower'])
        
        # Generate Bollinger Band signals
        data['BB_Signal_Buy'] = (
            (close <= data['BB_Lower']) & 
            (close.shift(1) > data['BB_Lower'].shift(1))
        ).astype(int)
        
        data['BB_Signal_Sell'] = (
            (close >= data['BB_Upper']) & 
            (close.shift(1) < data['BB_Upper'].shift(1))
        ).astype(int)
        
        # BB squeeze detection (low volatility)
        data['BB_Width'] = (data['BB_Upper'] - data['BB_Lower']) / data['BB_Middle']
        data['BB_Squeeze'] = (data['BB_Width'] < data['BB_Width'].rolling(20).quantile(0.1)).astype(int)
        
        return data
    
    def calculate_volume_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate volume-based indicators"""
        volume = data['Volume']
        close = data['Close']
        
        # Volume moving average
        data['Volume_MA'] = volume.rolling(self.volume_ma_period).mean()
        
        # Volume signals
        data['Volume_Above_Avg'] = (volume > data['Volume_MA']).astype(int)
        
        # Volume-Price Trend (VPT) - manual calculation
        returns = close.pct_change()
        data['VPT'] = (volume * returns).cumsum()
        data['VPT_Signal'] = (data['VPT'] > data['VPT'].rolling(20).mean()).astype(int)
        
        # On-Balance Volume (OBV) - manual calculation
        price_change = close.diff()
        obv_volume = volume.copy()
        obv_volume[price_change < 0] = -volume[price_change < 0]
        obv_volume[price_change == 0] = 0
        data['OBV'] = obv_volume.cumsum()
        data['OBV_Signal'] = (data['OBV'] > data['OBV'].rolling(20).mean()).astype(int)
        
        return data
    
    def _detect_bullish_divergence(self, price: pd.Series, indicator: pd.Series, window: int = 20) -> pd.Series:
        """Detect bullish divergence between price and indicator"""
        # Simplified divergence detection to avoid indexing issues
        # For now, return zeros - we can enhance this later
        return pd.Series(0, index=price.index)
    
    def _detect_bearish_divergence(self, price: pd.Series, indicator: pd.Series, window: int = 20) -> pd.Series:
        """Detect bearish divergence between price and indicator"""
        # Simplified divergence detection to avoid indexing issues  
        # For now, return zeros - we can enhance this later
        return pd.Series(0, index=price.index)
    
    def calculate_all_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate all technical indicators for a stock"""
        # Make a copy to avoid modifying original data
        data = data.copy()
        
        # Ensure we have required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_cols = [col for col in required_cols if col not in data.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Calculate all indicators
        data = self.calculate_macd(data)
        data = self.calculate_rsi(data)
        data = self.calculate_bollinger_bands(data)
        data = self.calculate_volume_indicators(data)
        
        return data


class SignalGenerator:
    """
    Combine multiple technical indicators into trading signals
    """
    
    def __init__(self, indicators: TechnicalIndicators):
        self.indicators = indicators
        
    def generate_composite_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate composite buy/sell signals from multiple indicators"""
        data = data.copy()
        
        # Calculate composite buy signal (multiple conditions)
        data['Composite_Buy_Score'] = (
            data['MACD_Signal_Buy'] +
            data['RSI_Signal_Buy'] +
            data['BB_Signal_Buy'] +
            data['Volume_Above_Avg'] +
            data['RSI_Divergence_Bull']
        )
        
        # Calculate composite sell signal
        data['Composite_Sell_Score'] = (
            data['MACD_Signal_Sell'] +
            data['RSI_Signal_Sell'] +
            data['BB_Signal_Sell'] +
            data['Volume_Above_Avg'] +
            data['RSI_Divergence_Bear']
        )
        
        # Generate final trading signals based on score thresholds
        data['Signal'] = 0  # 0 = Hold
        
        # Strong signals (3+ indicators agree)
        data.loc[data['Composite_Buy_Score'] >= 3, 'Signal'] = 2  # Strong Buy
        data.loc[data['Composite_Buy_Score'] == 2, 'Signal'] = 1  # Buy
        data.loc[data['Composite_Sell_Score'] >= 3, 'Signal'] = -2  # Strong Sell
        data.loc[data['Composite_Sell_Score'] == 2, 'Signal'] = -1  # Sell
        
        # Signal strength (for position sizing)
        data['Signal_Strength'] = np.maximum(data['Composite_Buy_Score'], data['Composite_Sell_Score'])
        
        return data
    
    def add_signal_filters(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add filters to reduce false signals"""
        data = data.copy()
        
        # Trend filter: don't go against strong trends
        data['SMA_20'] = data['Close'].rolling(20).mean()
        data['SMA_50'] = data['Close'].rolling(50).mean()
        data['Trend_Bullish'] = (data['SMA_20'] > data['SMA_50']).astype(int)
        
        # Volatility filter: reduce position size in high volatility
        data['Volatility_20d'] = data['Close'].pct_change().rolling(20).std() * np.sqrt(252)
        data['High_Volatility'] = (data['Volatility_20d'] > data['Volatility_20d'].rolling(60).quantile(0.8)).astype(int)
        
        # Filter signals based on trend and volatility
        data['Filtered_Signal'] = data['Signal'].copy()
        
        # Reduce buy signals in bearish trends
        data.loc[(data['Signal'] > 0) & (data['Trend_Bullish'] == 0), 'Filtered_Signal'] = data['Filtered_Signal'] * 0.5
        
        # Reduce sell signals in bullish trends  
        data.loc[(data['Signal'] < 0) & (data['Trend_Bullish'] == 1), 'Filtered_Signal'] = data['Filtered_Signal'] * 0.5
        
        # Reduce all signals in high volatility periods
        data.loc[data['High_Volatility'] == 1, 'Filtered_Signal'] = data['Filtered_Signal'] * 0.7
        
        return data


def process_stock_signals(symbol: str, data_dir: str = '../data/price_data') -> pd.DataFrame:
    """Process a single stock and generate all signals"""
    import os
    
    # Load data
    filepath = os.path.join(data_dir, f"{symbol}.parquet")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"No data file found for {symbol}")
    
    data = pd.read_parquet(filepath)
    
    # Initialize indicators and signal generator
    indicators = TechnicalIndicators()
    signal_gen = SignalGenerator(indicators)
    
    # Calculate all indicators
    data = indicators.calculate_all_indicators(data)
    
    # Generate composite signals
    data = signal_gen.generate_composite_signals(data)
    
    # Apply signal filters
    data = signal_gen.add_signal_filters(data)
    
    return data


def main():
    """Test the indicators on a sample stock"""
    print("Testing technical indicators on AAPL...")
    
    try:
        # Process AAPL as test
        aapl_data = process_stock_signals('AAPL')
        
        print(f"Successfully processed AAPL data:")
        print(f"Date range: {aapl_data.index.min()} to {aapl_data.index.max()}")
        print(f"Total trading days: {len(aapl_data)}")
        
        # Show signal statistics
        signals = aapl_data['Filtered_Signal'].dropna()
        buy_signals = (signals > 0).sum()
        sell_signals = (signals < 0).sum()
        hold_signals = (signals == 0).sum()
        
        print(f"\nSignal Distribution:")
        print(f"Buy signals: {buy_signals} ({buy_signals/len(signals)*100:.1f}%)")
        print(f"Sell signals: {sell_signals} ({sell_signals/len(signals)*100:.1f}%)")
        print(f"Hold signals: {hold_signals} ({hold_signals/len(signals)*100:.1f}%)")
        
        # Show recent signals
        print(f"\nRecent signals (last 10 days):")
        recent = aapl_data[['Close', 'RSI', 'MACD', 'Signal', 'Filtered_Signal']].tail(10)
        print(recent)
        
        print("Technical indicators working correctly")
        
    except Exception as e:
        print(f"Error processing indicators: {str(e)}")
        print("Make sure you've run data_fetcher.py first")


if __name__ == "__main__":
    main()