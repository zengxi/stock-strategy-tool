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

    def run_all(self, progress_callback=None) -> Dict[str, List[StrategyResult]]:
        """
        Run all registered strategies and return results.
        :param progress_callback: Optional callback function(current_step, total_steps, message)
        """
        logger.info("Starting stock screening process...")
        
        # 1. Fetch all stock list
        if progress_callback: progress_callback(0, 100, "正在获取全市场股票列表...")
        all_stocks = self.data_fetcher.fetch_stock_list()
        
        # --- Optimization: Prefetch all K-lines if using SQLite ---
        # This significantly improves performance by reducing database roundtrips
        if hasattr(self.data_fetcher, 'prefetch_all'):
            if progress_callback: progress_callback(10, 100, "正在预加载 K 线数据 (加速中)...")
            from datetime import datetime, timedelta
            end_date = datetime.now()
            
            # Determine required data length based on strategy timeframes
            max_days = 250 # Default daily
            for strategy in self.strategies:
                if hasattr(strategy, 'timeframe'):
                    tf = strategy.timeframe
                    if tf in ['weekly', 'week', '1w']:
                        max_days = max(max_days, 1000) # ~3 years
                    elif tf in ['monthly', 'month', '1mo']:
                        max_days = max(max_days, 3000) # ~8 years
            
            start_date = end_date - timedelta(days=max_days)
            # Use a slightly larger range to be safe
            self.data_fetcher.prefetch_all(
                start_date.strftime('%Y-%m-%d'), 
                end_date.strftime('%Y-%m-%d')
            )
        
        results = {}
        
        # 2. Iterate through each strategy
        all_strategy_results = {}
        total_strategies = len(self.strategies)
        
        for i, strategy in enumerate(self.strategies):
            start_time = time.time()
            msg = f"正在执行策略 [{i+1}/{total_strategies}]: {strategy.name}..."
            logger.info(msg)
            if progress_callback: 
                # Map progress from 20% to 90%
                current_prog = 20 + int((i / total_strategies) * 70)
                progress_callback(current_prog, 100, msg)
            
            # 3. Apply strategy logic to all stocks
            strategy_results = strategy.screen(all_stocks)
            all_strategy_results[strategy.name] = strategy_results
            
            end_time = time.time()
            logger.info(f"Strategy {strategy.name} completed in {end_time - start_time:.2f} seconds. Found {len(strategy_results)} matches.")
        
        # --- 4. Intersection Logic: If multiple strategies, keep only common stocks ---
        if len(self.strategies) > 1:
            if progress_callback: progress_callback(95, 100, "正在计算多策略交集...")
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
            
        if progress_callback: progress_callback(100, 100, "选股完成！")
        return results
