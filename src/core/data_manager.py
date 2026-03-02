from core.data_fetcher import HttpDataFetcher
from core.database import Database
from loguru import logger
from datetime import datetime, timedelta
import pandas as pd
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

class DataManager:
    def __init__(self, http_fetcher: HttpDataFetcher, db: Database):
        self.http_fetcher = http_fetcher
        self.db = db
        self._db_lock = threading.Lock()
        self.market_base_date = None # Global market latest date found during sync_stock_list

    def sync_stock_list(self):
        """Update stock list from HTTP API to SQLite."""
        logger.info("Syncing stock list from API...")
        stocks = self.http_fetcher.fetch_stock_list()
        if stocks:
            # Detect the most frequent last_update_date to use as market base date
            dates = [s.last_update_date for s in stocks if s.last_update_date]
            if dates:
                self.market_base_date = max(set(dates), key=dates.count)
                logger.info(f"Detected global market latest date: {self.market_base_date}")
            
            with self._db_lock:
                self.db.save_stocks(stocks)
                # Update last sync time
                self.db.set_metadata("last_stock_sync", datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
            logger.info(f"Successfully synced {len(stocks)} stocks.")
            return True, len(stocks)
        return False, 0

    def _sync_single_stock(self, stock, retries=3):
        """
        Sync K-line for a single stock.
        Returns (success, skipped)
        """
        for attempt in range(retries):
            try:
                # 1. Get current date status
                last_date_str = self.db.get_last_kline_date(stock.symbol)
                
                # CRITICAL: Use stock date, fallback to market base date, fallback to local machine today
                market_today_str = stock.last_update_date or self.market_base_date or datetime.now().strftime('%Y-%m-%d')
                
                # Case 1: Database is already up to date with the latest market data
                if last_date_str and last_date_str >= market_today_str:
                    return True, True # Success, Skipped
                
                # Case 2: Only the latest market data is missing (Very common scenario)
                # Use the shortcut from StockInfo (batch quote) to save one HTTP request
                if last_date_str:
                    # If we have O/H/L/C in 'stock' for the missing day
                    if stock.open and stock.price > 0:
                        # Construct a one-row DataFrame
                        df_today = pd.DataFrame([{
                            'date': market_today_str,
                            'open': stock.open, 'close': stock.price,
                            'high': stock.high, 'low': stock.low,
                            'volume': stock.volume, 'amount': stock.amount
                        }])
                        df_today['date'] = pd.to_datetime(df_today['date'])
                        df_today.set_index('date', inplace=True)
                        with self._db_lock:
                            self.db.save_klines(stock.symbol, df_today)
                        return True, False # Success, Not Skipped (updated today)

                # Case 3: Multiple days missing OR no data at all (New stock) OR Case 2 shortcut failed
                # We need to call the historical K-line API to "fill the gap"
                if not last_date_str:
                    start_dt = datetime.strptime(market_today_str, '%Y-%m-%d') - timedelta(days=365)
                else:
                    start_dt = datetime.strptime(last_date_str, '%Y-%m-%d') + timedelta(days=1)
                
                # Double check: if start_date is still <= market_today_str
                if start_dt.strftime('%Y-%m-%d') > market_today_str:
                    return True, True # Success, Skipped

                # Fetch missing range: [last_date + 1, market_today]
                df_history = self.http_fetcher.fetch_k_data(
                    stock.symbol, 
                    start_dt.strftime('%Y-%m-%d'), 
                    market_today_str
                )
                
                if not df_history.empty:
                    with self._db_lock:
                        self.db.save_klines(stock.symbol, df_history)
                return True, False # Success, Not Skipped
                    
            except Exception as e:
                if attempt < retries - 1:
                    logger.warning(f"Retry {attempt + 1} for {stock.symbol} due to: {e}")
                    time.sleep(0.5)
                else:
                    logger.error(f"Failed to sync {stock.symbol} after {retries} attempts: {e}")
                    return False, False

    def sync_all_klines(self, progress_callback=None, max_workers=30):
        """
        Incrementally update K-lines for all stocks using multi-threading.
        """
        # 1. Update stock list first to get current O/H/L/C (batch quote)
        success, _ = self.sync_stock_list()
        if not success:
            logger.error("Failed to fetch stock list before K-line sync.")
            return 0, 0

        stocks = self.db.get_all_stocks()
        total = len(stocks)
        success_count = 0
        skip_count = 0
        
        logger.info(f"Starting parallel incremental sync for {total} stocks with {max_workers} workers.")
        
        start_time = time.time()
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Map stocks to futures
            future_to_stock = {executor.submit(self._sync_single_stock, stock): stock for stock in stocks}
            
            for i, future in enumerate(as_completed(future_to_stock)):
                stock = future_to_stock[future]
                try:
                    res_success, res_skipped = future.result()
                    if res_success:
                        success_count += 1
                        if res_skipped:
                            skip_count += 1
                except Exception as e:
                    logger.error(f"Future error for {stock.symbol}: {e}")
                
                if progress_callback and (i + 1) % 50 == 0: 
                    progress_callback(i + 1, total)
        
        end_time = time.time()
        duration = end_time - start_time
        
        if success_count > 0:
            with self._db_lock:
                self.db.set_metadata("last_kline_sync", datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
                
        logger.info(f"Sync completed in {duration:.2f}s. Total: {total}, Updated/Verified: {success_count}, Skipped (Already up-to-date): {skip_count}")
        return success_count, total
