"""
Module for loading and preparing financial data
"""

import os
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional, Tuple
from src.config import (ASSETS, START_DATE, END_DATE, RAW_DATA_DIR,
                        VOLATILITY_WINDOW, DATA_INTERVAL, MAX_DAILY_CHANGE,
                        ML_LOOKBACK_DAYS, DATA_PERIOD_DAYS)

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """
    Class for loading and processing financial data
    """

    def __init__(self):
        self.data_cache = {}  # Cache for loaded data

    def fetch_asset_data(self,
                         symbol: str,
                         period: str = None,
                         start_date: datetime = None,
                         end_date: datetime = None) -> pd.DataFrame:
        """
        Downloads data for a specific asset

        Args:
            symbol: Asset symbol (e.g. "AAPL", "EURUSD=X")
            period: Download period ("1mo", "3mo", "6mo", "1y", "2y", "5y")
            start_date: Start date
            end_date: End date

        Returns:
            DataFrame with historical data
        """
        try:
            if not start_date and not end_date:
                start_date = pd.Timestamp(START_DATE)
                end_date = pd.Timestamp(END_DATE)

            logger.info(f"Loading data for {symbol} from {start_date} to {end_date}")

            ticker = yf.Ticker(symbol)

            if period:
                data = ticker.history(period=period, interval=DATA_INTERVAL)
            else:
                data = ticker.history(start=start_date, end=end_date, interval=DATA_INTERVAL)

            if data.empty:
                logger.warning(f"No data found for {symbol}")
                return pd.DataFrame()

            data = self._clean_data(data, symbol)

            cache_key = f"{symbol}_{start_date}_{end_date}"
            self.data_cache[cache_key] = data

            logger.info(f"Loaded {len(data)} records for {symbol}")
            return data

        except Exception as e:
            logger.error(f"Error loading data for {symbol}: {str(e)}")
            return pd.DataFrame()

    def _clean_data(self, data: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """
        Cleans and preprocesses raw data

        Args:
            data: Raw data from yfinance
            symbol: Asset symbol

        Returns:
            Cleaned DataFrame
        """
        try:
            cleaned_data = data.copy()

            cleaned_data = cleaned_data.dropna(subset=['Close'])

            if (cleaned_data['Close'] <= 0).any():
                logger.warning(f"Found negative or zero prices for {symbol}")
                cleaned_data = cleaned_data[cleaned_data['Close'] > 0]

            if len(cleaned_data) > 1:
                threshold = MAX_DAILY_CHANGE * 3 if symbol in ["UAH=X", "USDUAH=X"] else MAX_DAILY_CHANGE
                price_changes = cleaned_data['Close'].pct_change().abs()
                outliers = price_changes > threshold
                if outliers.any():
                    logger.warning(f"Removed {outliers.sum()} extreme outliers for {symbol}")
                    cleaned_data = cleaned_data[~outliers]

            cleaned_data = cleaned_data.sort_index()
            cleaned_data = self._add_features(cleaned_data)

            return cleaned_data

        except Exception as e:
            logger.error(f"Error cleaning data for {symbol}: {str(e)}")
            return data

    def _add_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Adds technical indicators and features

        Args:
            data: Cleaned data

        Returns:
            DataFrame with additional features
        """
        try:
            df = data.copy()

            df['returns'] = df['Close'].pct_change()
            df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))
            df['volatility'] = df['returns'].rolling(window=VOLATILITY_WINDOW).std()
            df['daily_range'] = (df['High'] - df['Low']) / df['Close']
            df['close_position'] = (df['Close'] - df['Low']) / (df['High'] - df['Low'])

            if 'Volume' in df.columns and df['Volume'].sum() > 0:
                avg_volume = df['Volume'].rolling(window=20).mean()
                df['volume_ratio'] = df['Volume'] / avg_volume
            else:
                df['volume_ratio'] = 1.0

            df = df.dropna()
            return df

        except Exception as e:
            logger.error(f"Error adding features: {str(e)}")
            return data

    def load_multiple_assets(self,
                             symbols: List[str] = None,
                             **kwargs) -> Dict[str, pd.DataFrame]:
        """
        Loads data for multiple assets

        Args:
            symbols: List of asset symbols
            **kwargs: Additional parameters for fetch_asset_data

        Returns:
            Dict {symbol: DataFrame}
        """
        if symbols is None:
            symbols = ASSETS

        logger.info(f"Loading data for {len(symbols)} assets: {symbols}")

        data_dict = {}
        failed_symbols = []

        for symbol in symbols:
            try:
                data = self.fetch_asset_data(symbol, **kwargs)
                if not data.empty:
                    data_dict[symbol] = data
                    logger.info(f"OK {symbol}: loaded {len(data)} records")
                else:
                    failed_symbols.append(symbol)
                    logger.warning(f"FAILED {symbol}: no data loaded")

            except Exception as e:
                failed_symbols.append(symbol)
                logger.error(f"FAILED {symbol}: error - {str(e)}")

        if failed_symbols:
            logger.warning(f"Could not load data for: {failed_symbols}")

        logger.info(f"Successfully loaded {len(data_dict)} of {len(symbols)} assets")
        return data_dict

    def get_correlation_matrix(self,
                               data_dict: Dict[str, pd.DataFrame],
                               price_column: str = 'Close') -> pd.DataFrame:
        """
        Calculates correlation matrix between assets
        """
        try:
            price_data = pd.DataFrame()

            for symbol, data in data_dict.items():
                if price_column in data.columns:
                    price_data[symbol] = data[price_column]

            correlation_matrix = price_data.corr()
            logger.info("Correlation matrix calculated")
            return correlation_matrix

        except Exception as e:
            logger.error(f"Error calculating correlation: {str(e)}")
            return pd.DataFrame()

    def prepare_ml_dataset(self,
                           data: pd.DataFrame,
                           target_column: str = 'returns',
                           lookback_period: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepares dataset for machine learning
        """
        if lookback_period is None:
            lookback_period = ML_LOOKBACK_DAYS

        try:
            feature_columns = ['returns', 'volatility', 'daily_range', 'close_position']
            if 'volume_ratio' in data.columns:
                feature_columns.append('volume_ratio')

            available_features = [col for col in feature_columns if col in data.columns]

            if not available_features:
                logger.error("No features available for ML")
                return np.array([]), np.array([])

            feature_data = data[available_features].values
            target_data = data[target_column].values

            X, y = [], []
            for i in range(lookback_period, len(feature_data)):
                X.append(feature_data[i - lookback_period:i])
                y.append(target_data[i])

            X = np.array(X)
            y = np.array(y)

            logger.info(f"ML dataset prepared: {X.shape} features, {y.shape} targets")
            return X, y

        except Exception as e:
            logger.error(f"Error preparing ML dataset: {str(e)}")
            return np.array([]), np.array([])

    def get_market_data_summary(self, data_dict: Dict[str, pd.DataFrame]) -> Dict:
        """
        Creates summary statistics for market data
        """
        try:
            summary = {
                'total_assets': len(data_dict),
                'assets': [],
                'date_range': {},
                'data_quality': {}
            }

            all_dates = []

            for symbol, data in data_dict.items():
                if data.empty:
                    continue

                asset_info = {
                    'symbol': symbol,
                    'total_records': len(data),
                    'start_date': data.index.min(),
                    'end_date': data.index.max(),
                    'avg_daily_return': data['returns'].mean() if 'returns' in data.columns else None,
                    'volatility': data['returns'].std() if 'returns' in data.columns else None,
                    'missing_data_pct': (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100
                }

                summary['assets'].append(asset_info)
                all_dates.extend([data.index.min(), data.index.max()])

            if all_dates:
                summary['date_range'] = {
                    'earliest': min(all_dates),
                    'latest': max(all_dates)
                }

            if summary['assets']:
                avg_missing = np.mean([a['missing_data_pct'] for a in summary['assets']])
                summary['data_quality'] = {
                    'average_missing_data_pct': avg_missing,
                    'data_quality_score': max(0, 100 - avg_missing)
                }

            logger.info("Market data summary created")
            return summary

        except Exception as e:
            logger.error(f"Error creating summary: {str(e)}")
            return {}

    def save_data_to_csv(self,
                         data_dict: Dict[str, pd.DataFrame],
                         output_dir: str = None):
        """
        Saves data to CSV files
        """
        if output_dir is None:
            output_dir = RAW_DATA_DIR

        try:
            os.makedirs(output_dir, exist_ok=True)
            saved_files = []

            for symbol, data in data_dict.items():
                if data.empty:
                    continue

                clean_symbol = symbol.replace('=', '_').replace('/', '_')
                filename = os.path.join(output_dir, f"{clean_symbol}_data.csv")
                data.to_csv(filename)
                saved_files.append(filename)
                logger.info(f"Saved {symbol} to {filename}")

            logger.info(f"Total saved: {len(saved_files)} files")
            return saved_files

        except Exception as e:
            logger.error(f"Error saving data: {str(e)}")
            return []


# Helper functions
def quick_load_asset(symbol: str, period: str = "1y") -> pd.DataFrame:
    loader = DataLoader()
    return loader.fetch_asset_data(symbol, period=period)


def quick_load_portfolio(symbols: List[str] = None, period: str = "1y") -> Dict[str, pd.DataFrame]:
    loader = DataLoader()
    return loader.load_multiple_assets(symbols, period=period)


def calculate_portfolio_returns(data_dict: Dict[str, pd.DataFrame],
                                weights: Dict[str, float] = None) -> pd.DataFrame:
    try:
        returns_data = pd.DataFrame()

        for symbol, data in data_dict.items():
            if 'returns' in data.columns:
                returns_data[symbol] = data['returns']

        if returns_data.empty:
            logger.error("No return data available")
            return pd.DataFrame()

        if weights is None:
            num_assets = len(returns_data.columns)
            weights = {symbol: 1.0 / num_assets for symbol in returns_data.columns}

        portfolio_returns = pd.Series(0, index=returns_data.index)

        for symbol in returns_data.columns:
            if symbol in weights:
                portfolio_returns += returns_data[symbol] * weights[symbol]

        result = pd.DataFrame({
            'portfolio_returns': portfolio_returns,
            'cumulative_returns': (1 + portfolio_returns).cumprod() - 1
        })

        logger.info("Portfolio returns calculated")
        return result

    except Exception as e:
        logger.error(f"Error calculating portfolio returns: {str(e)}")
        return pd.DataFrame()

# ── NBU Ukrainian data ────────────────────────────────────────

import requests
import time as _time

def fetch_nbu_usd_uah(
    start_date: str = "20200101",
    end_date: str = None,
    retries: int = 3,
) -> pd.DataFrame:
    """Fetches official UAH/USD rate from NBU Open API."""
    if end_date is None:
        from datetime import date
        end_date = date.today().strftime("%Y%m%d")

    url      = "https://bank.gov.ua/NBU_Exchange/exchange_site"
    all_data = []
    dates    = pd.date_range(start=start_date, end=end_date, freq="MS")

    for d in dates:
        params = {
            "start":   d.strftime("%Y%m%d"),
            "end":     (d + pd.offsets.MonthEnd(1)).strftime("%Y%m%d"),
            "valcode": "USD",
            "sort":    "exchangedate",
            "order":   "asc",
            "json":    "",
        }
        for attempt in range(retries):
            try:
                resp = requests.get(url, params=params, timeout=15)
                data = resp.json()
                for item in data:
                    all_data.append({
                        "date":    pd.to_datetime(
                            item["exchangedate"], format="%d.%m.%Y"
                        ),
                        "uah_usd": float(item["rate"]),
                    })
                break
            except Exception as e:
                if attempt < retries - 1:
                    _time.sleep(2)
                else:
                    logger.warning(f"NBU API failed for {d.date()}: {e}")

    if not all_data:
        logger.error("No NBU data retrieved")
        return pd.DataFrame()

    df = (
        pd.DataFrame(all_data)
        .set_index("date")
        .sort_index()
    )
    df = df[~df.index.duplicated()]
    logger.info(
        f"NBU UAH/USD: {len(df)} records | "
        f"{df.index[0].date()} → {df.index[-1].date()}"
    )
    return df


def add_uah_features(
    df: pd.DataFrame,
    nbu_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merges NBU UAH/USD into price DataFrame and adds UAH features."""
    result = df.copy()

    # Прибираємо timezone з обох індексів для сумісності
    result.index = result.index.tz_localize(None) if result.index.tz is None \
                   else result.index.tz_convert(None)
    nbu_index_clean = nbu_df.index.tz_localize(None) if nbu_df.index.tz is None \
                      else nbu_df.index.tz_convert(None)
    nbu_series = pd.Series(nbu_df["uah_usd"].values, index=nbu_index_clean)

    nbu_aligned = nbu_series.reindex(result.index, method="ffill")

    result["uah_usd"]        = nbu_aligned
    result["uah_returns"]    = result["uah_usd"].pct_change()
    result["uah_volatility"] = (
        result["uah_returns"]
        .rolling(window=20, min_periods=5)
        .std()
    )
    result["price_uah"] = result["Close"] * result["uah_usd"]

    logger.info("UAH features added: uah_usd, uah_returns, uah_volatility, price_uah")
    return result

if __name__ == "__main__":
    loader = DataLoader()
    data = loader.load_multiple_assets()
    loader.save_data_to_csv(data)
    summary = loader.get_market_data_summary(data)
    print(summary)