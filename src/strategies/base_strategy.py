import abc
from typing import List, Optional, Dict, Any
from core.models import StockInfo, StrategyResult
from core.data_fetcher import BaseDataFetcher
from datetime import datetime

class BaseStrategy(abc.ABC):
    def __init__(self, name: str, data_fetcher: BaseDataFetcher, timeframe: str = "daily"):
        """
        :param timeframe: 'daily', 'weekly', 'monthly'
        """
        self.name = name
        self.data_fetcher = data_fetcher
        self.timeframe = timeframe.lower()

    @abc.abstractmethod
    def screen(self, stock_list: List[StockInfo]) -> List[StrategyResult]:
        """
        The main strategy screening logic.
        Iterate through the stock list and return a list of matching stocks.
        """
        pass

    def resample_data(self, df_daily, timeframe: str = None):
        """
        Helper to resample Daily Polars DataFrame to Weekly/Monthly.
        df_daily must be a Polars DataFrame with columns: date, open, high, low, close, volume, symbol (optional)
        """
        import polars as pl
        
        target_tf = timeframe.lower() if timeframe else self.timeframe
        
        # If daily, return as is
        if target_tf in ["daily", "1d"]:
            return df_daily
            
        # Map to Polars interval
        interval_map = {
            "weekly": "1w",
            "week": "1w",
            "1w": "1w",
            "monthly": "1mo",
            "month": "1mo",
            "1mo": "1mo"
        }
        
        every = interval_map.get(target_tf)
        if not every:
            return df_daily
            
        # Ensure date is sorted
        df_daily = df_daily.sort("date")
        
        # Check if we need to group by symbol
        has_symbol = "symbol" in df_daily.columns
        
        if has_symbol:
            # Group by symbol + dynamic resampling
            q = df_daily.group_by_dynamic(
                "date", 
                every=every, 
                group_by="symbol", 
                closed="left"
            )
        else:
            # Just dynamic resampling
            q = df_daily.group_by_dynamic(
                "date", 
                every=every, 
                closed="left"
            )
            
        return q.agg([
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
            pl.col("date").last().alias("period_end_date")
        ]).with_columns(
            pl.col("period_end_date").alias("date")
        ).drop("period_end_date").sort(["symbol", "date"] if has_symbol else "date")

    def get_k_data(self, symbol: str, days: int = 30):
        """Helper to get recent K-line data for screening."""
        from datetime import timedelta
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        return self.data_fetcher.fetch_k_data(
            symbol, 
            start_date.strftime('%Y-%m-%d'), 
            end_date.strftime('%Y-%m-%d')
        )
