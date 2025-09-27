import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
import os
from datetime import datetime, timedelta
warnings.filterwarnings('ignore')

class PortfolioManager:
    """
    Handles position sizing, portfolio construction, and risk management
    """
    
    def __init__(self, initial_capital: float = 100000):
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        
        # Position sizing parameters
        self.max_position_size = 0.05  # Max 5% per stock
        self.max_portfolio_positions = 20  # Max 20 stocks at once
        self.min_position_size = 0.01  # Min 1% per stock
        
        # Risk management parameters
        self.max_portfolio_risk = 0.15  # Max 15% portfolio drawdown
        self.stop_loss_pct = 0.08  # 8% stop loss per position
        self.transaction_cost = 0.0005  # 0.05% per trade (realistic for retail)
        
        # Current holdings
        self.positions = {}  # {symbol: {'shares': int, 'entry_price': float, 'entry_date': date}}
        self.cash = initial_capital
        
    def calculate_position_size(self, signal_strength: float, price: float, 
                              volatility: float = None) -> float:
        """
        Calculate position size using signal strength and volatility
        Enhanced Kelly Criterion approach
        """
        
        # Base position size from signal strength (0-5 scale)
        base_size = min(signal_strength / 5.0, 1.0) * self.max_position_size
        
        # Adjust for volatility if provided
        if volatility is not None:
            # Reduce position size for high volatility stocks
            vol_adjustment = min(1.0, 0.20 / max(volatility, 0.05))  # Target 20% annual vol
            base_size *= vol_adjustment
            
        # Ensure minimum position size
        if base_size > 0:
            base_size = max(base_size, self.min_position_size)
            
        # Limit based on available cash
        max_affordable = min(base_size, self.cash / (price * (1 + self.transaction_cost)))
        
        return max_affordable
    
    def calculate_portfolio_value(self, current_prices: Dict[str, float]) -> float:
        """Calculate current portfolio value"""
        portfolio_value = self.cash
        
        for symbol, position in self.positions.items():
            if symbol in current_prices:
                portfolio_value += position['shares'] * current_prices[symbol]
                
        return portfolio_value
    
    def calculate_var(self, returns: pd.Series, confidence: float = 0.05) -> float:
        """Calculate Value at Risk (VaR) at given confidence level"""
        if len(returns) < 30:  # Need minimum data
            return 0.0
        return returns.quantile(confidence)
    
    def should_stop_loss(self, symbol: str, current_price: float) -> bool:
        """Check if position should be stopped out"""
        if symbol not in self.positions:
            return False
            
        entry_price = self.positions[symbol]['entry_price']
        current_loss = (entry_price - current_price) / entry_price
        
        return current_loss >= self.stop_loss_pct


class Backtester:
    """
    Main backtesting engine with walk-forward analysis and performance metrics
    """
    
    def __init__(self, start_date: str = '2018-01-01', end_date: str = '2021-12-31'):
        self.start_date = pd.to_datetime(start_date).tz_localize('America/New_York')
        self.end_date = pd.to_datetime(end_date).tz_localize('America/New_York')
        self.portfolio_manager = PortfolioManager()
        
        # Backtesting parameters
        self.rebalance_frequency = 'weekly'  # How often to check signals
        self.lookback_period = 252  # Days for rolling calculations
        self.walk_forward_period = 63  # Retrain every quarter
        
        # Results storage
        self.equity_curve = []
        self.trade_log = []
        self.daily_returns = []
        self.benchmark_returns = []
        
    def load_stock_data(self, data_dir: str = '../data/price_data') -> Dict[str, pd.DataFrame]:
        """Load all stock data for backtesting"""
        stock_data = {}
        
        for file in os.listdir(data_dir):
            if file.endswith('.parquet'):
                symbol = file.replace('.parquet', '')
                try:
                    data = pd.read_parquet(os.path.join(data_dir, file))
                    
                    # Handle timezone issues
                    if data.index.tz is None:
                        data.index = data.index.tz_localize('America/New_York')
                    elif data.index.tz != self.start_date.tz:
                        data.index = data.index.tz_convert('America/New_York')
                    
                    # Filter date range
                    data = data[(data.index >= self.start_date) & (data.index <= self.end_date)]
                    if len(data) > 100:  # Ensure sufficient data
                        stock_data[symbol] = data
                except Exception as e:
                    print(f"Error loading {symbol}: {e}")
                    
        print(f"Loaded data for {len(stock_data)} stocks")
        return stock_data
    
    def prepare_signals(self, stock_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Generate signals for all stocks"""
        import sys
        import os
        sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'indicators'))
        from technical_indicators import process_stock_signals
        
        signals_data = {}
        
        for symbol, data in stock_data.items():
            try:
                # Generate signals using our technical indicators
                signals = process_stock_signals(symbol, '../data/price_data')
                
                # Handle timezone for signals data
                if signals.index.tz is None:
                    signals.index = signals.index.tz_localize('America/New_York')
                elif signals.index.tz != self.start_date.tz:
                    signals.index = signals.index.tz_convert('America/New_York')
                
                # Filter date range
                signals = signals[(signals.index >= self.start_date) & (signals.index <= self.end_date)]
                signals_data[symbol] = signals
                
            except Exception as e:
                print(f"Error generating signals for {symbol}: {e}")
                
        return signals_data
    
    def execute_rebalancing(self, current_date: pd.Timestamp, 
                          signals_data: Dict[str, pd.DataFrame]) -> None:
        """Execute portfolio rebalancing based on current signals"""
        
        current_prices = {}
        current_signals = {}
        
        # Get current data for all stocks
        for symbol, data in signals_data.items():
            if current_date in data.index:
                row = data.loc[current_date]
                current_prices[symbol] = row['Close']
                current_signals[symbol] = {
                    'signal': row.get('Filtered_Signal', 0),
                    'signal_strength': abs(row.get('Signal_Strength', 0)),
                    'volatility': row.get('Volatility_20d', 0.2)
                }
        
        # Calculate current portfolio value
        portfolio_value = self.portfolio_manager.calculate_portfolio_value(current_prices)
        
        # Check stop losses first
        stop_loss_symbols = []
        for symbol in list(self.portfolio_manager.positions.keys()):
            if symbol in current_prices:
                if self.portfolio_manager.should_stop_loss(symbol, current_prices[symbol]):
                    stop_loss_symbols.append(symbol)
        
        # Execute stop losses
        for symbol in stop_loss_symbols:
            self._execute_sell(symbol, current_prices[symbol], current_date, "Stop Loss")
        
        # Generate new buy signals
        buy_candidates = []
        for symbol, signal_data in current_signals.items():
            if signal_data['signal'] > 0.5:  # Buy threshold
                buy_candidates.append((symbol, signal_data))
        
        # Sort by signal strength
        buy_candidates.sort(key=lambda x: x[1]['signal_strength'], reverse=True)
        
        # Execute buys (limit to max positions)
        current_positions = len(self.portfolio_manager.positions)
        max_new_positions = self.portfolio_manager.max_portfolio_positions - current_positions
        
        for i, (symbol, signal_data) in enumerate(buy_candidates[:max_new_positions]):
            if symbol not in self.portfolio_manager.positions:  # Don't double-buy
                self._execute_buy(symbol, current_prices[symbol], current_date, signal_data)
        
        # Generate sell signals for existing positions
        for symbol in list(self.portfolio_manager.positions.keys()):
            if symbol in current_signals:
                if current_signals[symbol]['signal'] < -0.5:  # Sell threshold
                    self._execute_sell(symbol, current_prices[symbol], current_date, "Signal")
        
        # Record portfolio state
        self._record_portfolio_state(current_date, portfolio_value, current_prices)
    
    def _execute_buy(self, symbol: str, price: float, date: pd.Timestamp, 
                     signal_data: Dict) -> None:
        """Execute a buy order"""
        
        position_size = self.portfolio_manager.calculate_position_size(
            signal_data['signal_strength'], 
            price, 
            signal_data.get('volatility')
        )
        
        if position_size > 0:
            shares_to_buy = int((self.portfolio_manager.cash * position_size) / 
                              (price * (1 + self.portfolio_manager.transaction_cost)))
            
            if shares_to_buy > 0:
                cost = shares_to_buy * price * (1 + self.portfolio_manager.transaction_cost)
                
                if cost <= self.portfolio_manager.cash:
                    # Execute trade
                    self.portfolio_manager.positions[symbol] = {
                        'shares': shares_to_buy,
                        'entry_price': price,
                        'entry_date': date
                    }
                    self.portfolio_manager.cash -= cost
                    
                    # Log trade
                    self.trade_log.append({
                        'date': date,
                        'symbol': symbol,
                        'action': 'BUY',
                        'shares': shares_to_buy,
                        'price': price,
                        'value': cost,
                        'signal_strength': signal_data['signal_strength']
                    })
    
    def _execute_sell(self, symbol: str, price: float, date: pd.Timestamp, 
                      reason: str) -> None:
        """Execute a sell order"""
        
        if symbol in self.portfolio_manager.positions:
            position = self.portfolio_manager.positions[symbol]
            shares = position['shares']
            entry_price = position['entry_price']
            
            # Calculate proceeds (after transaction costs)
            proceeds = shares * price * (1 - self.portfolio_manager.transaction_cost)
            
            # Update cash and remove position
            self.portfolio_manager.cash += proceeds
            del self.portfolio_manager.positions[symbol]
            
            # Calculate return
            total_return = (price - entry_price) / entry_price
            
            # Log trade
            self.trade_log.append({
                'date': date,
                'symbol': symbol,
                'action': 'SELL',
                'shares': shares,
                'price': price,
                'value': proceeds,
                'entry_price': entry_price,
                'return': total_return,
                'reason': reason
            })
    
    def _record_portfolio_state(self, date: pd.Timestamp, portfolio_value: float, 
                               current_prices: Dict[str, float]) -> None:
        """Record current portfolio state for equity curve"""
        
        # Calculate daily return
        if len(self.equity_curve) > 0:
            prev_value = self.equity_curve[-1]['portfolio_value']
            daily_return = (portfolio_value - prev_value) / prev_value
        else:
            daily_return = 0.0
        
        self.daily_returns.append(daily_return)
        
        # Get benchmark return (SPY)
        if 'SPY' in current_prices and len(self.equity_curve) > 0:
            prev_spy = self.equity_curve[-1].get('spy_price', current_prices['SPY'])
            spy_return = (current_prices['SPY'] - prev_spy) / prev_spy
        else:
            spy_return = 0.0
        
        self.benchmark_returns.append(spy_return)
        
        # Record state
        self.equity_curve.append({
            'date': date,
            'portfolio_value': portfolio_value,
            'cash': self.portfolio_manager.cash,
            'positions_count': len(self.portfolio_manager.positions),
            'daily_return': daily_return,
            'spy_price': current_prices.get('SPY', 0),
            'spy_return': spy_return
        })
    
    def run_backtest(self) -> Dict:
        """Run the complete backtesting process"""
        
        print("Starting backtesting process...")
        print(f"Period: {self.start_date.date()} to {self.end_date.date()}")
        
        # Load data
        stock_data = self.load_stock_data()
        if len(stock_data) == 0:
            raise ValueError("No stock data loaded!")
        
        # Generate signals
        print("Generating technical signals...")
        signals_data = self.prepare_signals(stock_data)
        
        # Get all trading dates
        all_dates = set()
        for data in signals_data.values():
            all_dates.update(data.index)
        
        trading_dates = sorted(list(all_dates))
        trading_dates = [d for d in trading_dates if self.start_date <= d <= self.end_date]
        
        print(f"Backtesting over {len(trading_dates)} trading days...")
        
        # Run backtest day by day
        rebalance_counter = 0
        
        for i, current_date in enumerate(trading_dates):
            
            # Rebalance weekly (every 5 trading days)
            if i % 5 == 0 or i == 0:
                self.execute_rebalancing(current_date, signals_data)
                rebalance_counter += 1
            else:
                # Just record portfolio value on non-rebalancing days
                current_prices = {}
                for symbol, data in signals_data.items():
                    if current_date in data.index:
                        current_prices[symbol] = data.loc[current_date, 'Close']
                
                portfolio_value = self.portfolio_manager.calculate_portfolio_value(current_prices)
                self._record_portfolio_state(current_date, portfolio_value, current_prices)
            
            # Progress update
            if i % 50 == 0:
                progress = (i / len(trading_dates)) * 100
                print(f"Progress: {progress:.1f}% - Date: {current_date.date()}")
        
        print(f"Backtest completed! {rebalance_counter} rebalancing periods executed.")
        print(f"Total trades: {len(self.trade_log)}")
        
        # Calculate final performance metrics
        return self.calculate_performance_metrics()
    
    def calculate_performance_metrics(self) -> Dict:
        """Calculate comprehensive performance metrics"""
        
        if len(self.equity_curve) == 0:
            return {}
        
        # Convert to DataFrames for easier calculation
        equity_df = pd.DataFrame(self.equity_curve)
        equity_df.set_index('date', inplace=True)
        
        returns_series = pd.Series(self.daily_returns)
        benchmark_series = pd.Series(self.benchmark_returns)
        
        # Basic metrics
        total_return = (equity_df['portfolio_value'].iloc[-1] / self.portfolio_manager.initial_capital) - 1
        days = len(equity_df)
        annual_return = (1 + total_return) ** (252 / days) - 1
        
        # Risk metrics
        annual_volatility = returns_series.std() * np.sqrt(252)
        sharpe_ratio = (annual_return - 0.02) / annual_volatility if annual_volatility > 0 else 0  # Assume 2% risk-free rate
        
        # Drawdown calculation
        cumulative_returns = (1 + returns_series).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Benchmark comparison
        benchmark_total_return = (1 + benchmark_series).prod() - 1
        benchmark_annual_return = (1 + benchmark_total_return) ** (252 / days) - 1
        alpha = annual_return - benchmark_annual_return
        
        # Beta calculation
        if len(returns_series) > 1 and benchmark_series.std() > 0:
            beta = returns_series.cov(benchmark_series) / benchmark_series.var()
        else:
            beta = 0
        
        # Trading metrics
        trades_df = pd.DataFrame(self.trade_log)
        if len(trades_df) > 0:
            buy_trades = trades_df[trades_df['action'] == 'BUY']
            sell_trades = trades_df[trades_df['action'] == 'SELL']
            
            winning_trades = sell_trades[sell_trades['return'] > 0] if 'return' in sell_trades.columns else pd.DataFrame()
            losing_trades = sell_trades[sell_trades['return'] <= 0] if 'return' in sell_trades.columns else pd.DataFrame()
            
            win_rate = len(winning_trades) / len(sell_trades) if len(sell_trades) > 0 else 0
            avg_win = winning_trades['return'].mean() if len(winning_trades) > 0 else 0
            avg_loss = losing_trades['return'].mean() if len(losing_trades) > 0 else 0
            profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else 0
        else:
            win_rate = avg_win = avg_loss = profit_factor = 0
        
        metrics = {
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'benchmark_return': benchmark_annual_return,
            'alpha': alpha,
            'beta': beta,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'total_trades': len(self.trade_log),
            'final_portfolio_value': equity_df['portfolio_value'].iloc[-1]
        }
        
        return metrics


def main():
    """Run a sample backtest"""
    
    print("Initializing backtesting system...")
    
    # Initialize backtester
    backtester = Backtester(start_date='2018-01-01', end_date='2021-06-30')
    
    # Run backtest
    results = backtester.run_backtest()
    
    # Display results
    print("\n" + "="*50)
    print("BACKTESTING RESULTS")
    print("="*50)
    
    print(f"Total Return: {results['total_return']:.1%}")
    print(f"Annual Return: {results['annual_return']:.1%}")
    print(f"Annual Volatility: {results['annual_volatility']:.1%}")
    print(f"Sharpe Ratio: {results['sharpe_ratio']:.2f}")
    print(f"Maximum Drawdown: {results['max_drawdown']:.1%}")
    print(f"Alpha vs SPY: {results['alpha']:.1%}")
    print(f"Beta: {results['beta']:.2f}")
    print(f"Win Rate: {results['win_rate']:.1%}")
    print(f"Total Trades: {results['total_trades']}")
    print(f"Final Portfolio Value: ${results['final_portfolio_value']:,.0f}")
    
    print(f"\nBenchmark (SPY) Return: {results['benchmark_return']:.1%}")
    print(f"Outperformance: {results['alpha']:.1%}")
    
    print("\n✅ Backtesting completed successfully!")
    print("Next step: Create visualizations and detailed analysis")


if __name__ == "__main__":
    main()