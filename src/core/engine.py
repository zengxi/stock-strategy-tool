from typing import List, Dict, Any
from core.data_fetcher import BaseDataFetcher
from core.models import StockInfo, StrategyResult
from strategies.base_strategy import BaseStrategy
from loguru import logger
import time

class StockScreeningEngine:
    def __init__(self, data_fetcher: BaseDataFetcher):
        self.data_fetcher = data_fetcher
        self.strategies: List[BaseStrategy] = []

    def register_strategy(self, strategy: BaseStrategy):
        self.strategies.append(strategy)
        logger.info(f"Strategy {strategy.name} registered.")

    def run_all(self) -> Dict[str, List[StrategyResult]]:
        """
        Run all registered strategies on the full stock list.
        Returns a dictionary mapping strategy names to lists of results.
        """
        logger.info("Starting stock screening process...")
        
        # 1. Fetch full stock list
        all_stocks = self.data_fetcher.fetch_stock_list()
        logger.info(f"Fetched {len(all_stocks)} stocks from the market.")
        
        # --- Optimization: Prefetch all K-lines if using SQLite ---
        # This significantly improves performance by reducing database roundtrips
        if hasattr(self.data_fetcher, 'prefetch_all'):
            from datetime import datetime, timedelta
            end_date = datetime.now()
            start_date = end_date - timedelta(days=250)
            # Use a slightly larger range to be safe
            self.data_fetcher.prefetch_all(
                start_date.strftime('%Y-%m-%d'), 
                end_date.strftime('%Y-%m-%d')
            )
        
        results = {}
        
        # 2. Iterate through each strategy
        all_strategy_results = {}
        for strategy in self.strategies:
            start_time = time.time()
            logger.info(f"Executing strategy: {strategy.name}")
            
            # 3. Apply strategy logic to all stocks
            strategy_results = strategy.screen(all_stocks)
            all_strategy_results[strategy.name] = strategy_results
            
            end_time = time.time()
            logger.info(f"Strategy {strategy.name} completed in {end_time - start_time:.2f} seconds. Found {len(strategy_results)} matches.")
        
        # --- 4. Intersection Logic: If multiple strategies, keep only common stocks ---
        if len(self.strategies) > 1:
            logger.info("Computing intersection of results from all strategies...")
            
            # Get sets of symbols that passed each strategy
            symbol_sets = []
            for s_name, s_results in all_strategy_results.items():
                symbols = {res.stock_symbol for res in s_results}
                symbol_sets.append(symbols)
            
            if symbol_sets:
                # Find the intersection of all sets
                common_symbols = set.intersection(*symbol_sets)
                logger.info(f"Found {len(common_symbols)} stocks that satisfied ALL strategies.")
                
                # Filter results to keep only common stocks
                final_results = {}
                for s_name, s_results in all_strategy_results.items():
                    final_results[s_name] = [res for res in s_results if res.stock_symbol in common_symbols]
                results = final_results
            else:
                results = all_strategy_results
        else:
            results = all_strategy_results
            
        # --- Clean up cache to free memory ---
        if hasattr(self.data_fetcher, 'cache'):
            self.data_fetcher.cache = {}
            logger.info("SQLITE: Cache cleared after screening.")
            
        return results
