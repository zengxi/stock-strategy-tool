import abc
from typing import List, Optional, Dict, Any
from core.models import StockInfo, StrategyResult
from core.data_fetcher import BaseDataFetcher
from datetime import datetime

class BaseStrategy(abc.ABC):
    def __init__(self, name: str, data_fetcher: BaseDataFetcher):
        self.name = name
        self.data_fetcher = data_fetcher

    @abc.abstractmethod
    def screen(self, stock_list: List[StockInfo]) -> List[StrategyResult]:
        """
        The main strategy screening logic.
        Iterate through the stock list and return a list of matching stocks.
        """
        pass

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
