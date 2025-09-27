import yfinance as yf
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DataFetcher:
    def __init__(self, start_date='2018-01-01', end_date='2024-12-31'):
        self.start_date = start_date
        self.end_date = end_date
        self.data_dir = 'data/price_data'
        os.makedirs(self.data_dir, exist_ok=True)
        
        # S&P 500 top 50 liquid stocks for trading
        self.stock_universe = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'TSLA', 'META', 'BRK-B',
            'UNH', 'JNJ', 'V', 'WMT', 'JPM', 'MA', 'PG', 'HD', 'CVX', 'LLY',
            'ABBV', 'BAC', 'KO', 'AVGO', 'PEP', 'TMO', 'COST', 'MRK', 'ACN',
            'CSCO', 'DHR', 'VZ', 'ABT', 'ADBE', 'NKE', 'TXN', 'CRM', 'LIN',
            'NEE', 'QCOM', 'RTX', 'WFC', 'BMY', 'UPS', 'T', 'PM', 'SPGI',
            'HON', 'LOW', 'AMD', 'IBM', 'GS'
        ]
        
        # Add benchmark
        self.benchmark = 'SPY'
        
    def fetch_single_stock(self, symbol):
        """Fetch data for a single stock with error handling"""
        try:
            print(f"Fetching data for {symbol}...")
            stock = yf.Ticker(symbol)
            data = stock.history(start=self.start_date, end=self.end_date)
            
            if data.empty:
                print(f"No data found for {symbol}")
                return None
                
            # Clean data
            data = data.dropna()
            
            # Handle different column structures (some tickers have different columns)
            expected_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits']
            if len(data.columns) == len(expected_cols):
                data.columns = expected_cols
            else:
                # Keep original column names if mismatch - this handles SPY and other edge cases
                print(f"Column count mismatch for {symbol}: expected {len(expected_cols)}, got {len(data.columns)}")
                print(f"Keeping original columns: {list(data.columns)}")
            
            # Add basic validation
            if len(data) < 100:  # Need at least 100 trading days
                print(f"Insufficient data for {symbol}: {len(data)} days")
                return None
                
            # Add symbol column
            data['Symbol'] = symbol
            
            # Calculate basic metrics for validation
            data['Returns'] = data['Close'].pct_change()
            
            return data
            
        except Exception as e:
            print(f"Error fetching {symbol}: {str(e)}")
            return None
    
    def fetch_all_data(self):
        """Fetch data for all stocks in universe"""
        all_data = {}
        successful_symbols = []
        
        # Fetch individual stocks
        for symbol in self.stock_universe:
            data = self.fetch_single_stock(symbol)
            if data is not None:
                all_data[symbol] = data
                successful_symbols.append(symbol)
                
        # Fetch benchmark
        benchmark_data = self.fetch_single_stock(self.benchmark)
        if benchmark_data is not None:
            all_data[self.benchmark] = benchmark_data
            
        print(f"\nSuccessfully fetched data for {len(successful_symbols)} stocks")
        print(f"Failed to fetch: {set(self.stock_universe) - set(successful_symbols)}")
        
        return all_data
    
    def save_data(self, data_dict):
        """Save data to parquet files for efficient storage"""
        for symbol, data in data_dict.items():
            filepath = os.path.join(self.data_dir, f"{symbol}.parquet")
            data.to_parquet(filepath)
            print(f"Saved {symbol} data to {filepath}")
    
    def load_data(self, symbol):
        """Load data for a specific symbol"""
        filepath = os.path.join(self.data_dir, f"{symbol}.parquet")
        if os.path.exists(filepath):
            return pd.read_parquet(filepath)
        else:
            print(f"No data file found for {symbol}")
            return None
    
    def load_all_data(self):
        """Load all available data"""
        data_dict = {}
        for file in os.listdir(self.data_dir):
            if file.endswith('.parquet'):
                symbol = file.replace('.parquet', '')
                data_dict[symbol] = pd.read_parquet(os.path.join(self.data_dir, file))
        return data_dict
    
    def get_price_matrix(self, price_type='Close'):
        """Get price matrix for all stocks (useful for correlation analysis)"""
        all_data = self.load_all_data()
        
        if not all_data:
            print("No data available. Please fetch data first.")
            return None
        
        price_data = {}
        for symbol, data in all_data.items():
            price_data[symbol] = data[price_type]
        
        price_matrix = pd.DataFrame(price_data)
        return price_matrix.dropna()
    
    def data_quality_check(self):
        """Basic data quality checks"""
        all_data = self.load_all_data()
        
        print("\n=== DATA QUALITY REPORT ===")
        for symbol, data in all_data.items():
            print(f"\n{symbol}:")
            print(f"  Date range: {data.index.min()} to {data.index.max()}")
            print(f"  Total days: {len(data)}")
            print(f"  Missing values: {data.isnull().sum().sum()}")
            print(f"  Avg daily volume: {data['Volume'].mean():,.0f}")
            print(f"  Price range: ${data['Low'].min():.2f} - ${data['High'].max():.2f}")
            
            # Check for potential data issues
            returns = data['Returns'].dropna()
            extreme_returns = returns[abs(returns) > 0.2]  # >20% daily moves
            if len(extreme_returns) > 0:
                print(f"  Warning: {len(extreme_returns)} days with >20% daily moves")

def main():
    """Main execution function"""
    print("Starting data collection for trading strategy...")
    
    # Initialize data fetcher
    fetcher = DataFetcher()
    
    # Fetch all data
    all_data = fetcher.fetch_all_data()
    
    # Save data
    fetcher.save_data(all_data)
    
    # Run quality check
    fetcher.data_quality_check()
    
    print("\n=== DATA COLLECTION COMPLETE ===")
if __name__ == "__main__":
    main()