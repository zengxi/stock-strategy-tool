import abc
import requests
import pandas as pd
from typing import List, Dict, Any
from core.models import StockInfo
from loguru import logger

class BaseDataFetcher(abc.ABC):
    @abc.abstractmethod
    def fetch_stock_list(self) -> List[StockInfo]:
        """Fetch all stocks from the market."""
        pass

    @abc.abstractmethod
    def fetch_k_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch historical K-line data for a specific stock."""
        pass

class HttpDataFetcher(BaseDataFetcher):
    def __init__(self, api_base_url: str, api_key: str = None):
        self.api_base_url = api_base_url
        self.api_key = api_key

    def fetch_stock_list(self) -> List[StockInfo]:
        """
        Implementation for fetching the full list of A-share stocks via TDX-API.
        1. Fetch all codes via /api/codes
        2. Fetch quotes via /api/batch-quote in batches of 50
        """
        try:
            # 1. Fetch all codes
            url_codes = f"{self.api_base_url}/api/codes"
            logger.info(f"Fetching codes from: {url_codes}")
            response_codes = requests.get(url_codes, timeout=10)
            response_codes.raise_for_status()
            codes_data = response_codes.json()
            
            if codes_data.get("code") != 0:
                logger.error(f"Failed to fetch codes: {codes_data.get('message')}")
                return []
            
            all_codes_info = codes_data.get("data", {}).get("codes", [])
            if not all_codes_info:
                logger.warning("No codes found in the API response.")
                return []
                
            all_codes = [item['code'] for item in all_codes_info]
            code_to_name = {item['code']: item['name'] for item in all_codes_info}
            logger.info(f"Successfully fetched {len(all_codes)} stock codes.")
            
            stocks = []
            # 2. Fetch quotes in batches of 50
            batch_size = 50
            for i in range(0, len(all_codes), batch_size):
                batch = all_codes[i:i + batch_size]
                url_quote = f"{self.api_base_url}/api/batch-quote"
                
                try:
                    response_quote = requests.post(url_quote, json={"codes": batch}, timeout=10)
                    response_quote.raise_for_status()
                    quote_data = response_quote.json()
                    
                    if quote_data.get("code") == 0:
                        batch_data = quote_data.get("data", [])
                        if not batch_data:
                            logger.warning(f"Batch {i//batch_size + 1} returned empty data.")
                            continue
                            
                        def get_val(obj, *keys):
                            for k in keys:
                                if k in obj: return obj[k]
                            return 0

                        for item in batch_data:
                            symbol = item.get("Code") or item.get("code")
                            if not symbol: continue
                            
                            k = item.get("K", {}) or item.get("k", {})
                            
                            # 1. Standard price data (Close)
                            current_price = get_val(k, "Close", "close", "Price", "price", "C", "c") / 1000.0
                            if current_price == 0:
                                # Fallback to item level if K is empty
                                current_price = get_val(item, "Price", "price", "Close", "close", "C", "c") / 1000.0
                                if current_price == 0: continue
                                
                            # 2. Open/High/Low with multi-level and cross-field fallback
                            def get_price_val(k_obj, item_obj, keys, fallback):
                                val = get_val(k_obj, *keys)
                                if val == 0:
                                    # Try item level
                                    val = get_val(item_obj, *keys)
                                if val == 0:
                                    # Final fallback to Close if still 0 (prevents OHL=0 glitch)
                                    return fallback
                                return val / 1000.0

                            open_p = get_price_val(k, item, ["Open", "open", "O", "o"], current_price)
                            high_p = get_price_val(k, item, ["High", "high", "H", "h"], current_price)
                            low_p = get_price_val(k, item, ["Low", "low", "L", "l"], current_price)
                            
                            last_close = get_val(k, "Last", "last", "PreClose", "pre_close") / 1000.0
                            change_pct = 0.0
                            if last_close > 0:
                                change_pct = ((current_price - last_close) / last_close) * 100
                                
                            # Extract date from quote
                            raw_time = get_val(k, "Time", "time") or get_val(item, "Time", "time")
                            quote_date = None
                            if raw_time:
                                try:
                                    t_str = str(raw_time)
                                    if len(t_str) >= 8:
                                        if '-' in t_str:
                                            quote_date = t_str[:10]
                                        else:
                                            # YYYYMMDD...
                                            quote_date = f"{t_str[:4]}-{t_str[4:6]}-{t_str[6:8]}"
                                    elif len(t_str) > 0 and t_str.isdigit():
                                        # Might be a timestamp (seconds or ms)
                                        ts = int(t_str)
                                        if ts > 2000000000: # ms
                                            dt_obj = datetime.fromtimestamp(ts/1000.0)
                                        else: # seconds
                                            dt_obj = datetime.fromtimestamp(ts)
                                        quote_date = dt_obj.strftime('%Y-%m-%d')
                                except:
                                    pass
                            
                            stocks.append(StockInfo(
                                symbol=symbol,
                                name=code_to_name.get(symbol, "Unknown"),
                                price=current_price,
                                open=open_p,
                                high=high_p,
                                low=low_p,
                                change_pct=round(change_pct, 2),
                                market=str(get_val(item, "Exchange", "exchange", "Market", "market")),
                                volume=get_val(item, "TotalHand", "total_hand", "Volume", "volume"),
                                amount=get_val(item, "Amount", "amount") / 1000.0,
                                market_cap=get_val(item, "Amount", "amount") / 1000.0,
                                pe_ratio=None,
                                last_update_date=quote_date
                            ))
                    else:
                        logger.warning(f"Failed to fetch batch quote: {quote_data.get('message')}")
                except Exception as batch_err:
                    logger.error(f"Error fetching batch {i//batch_size + 1}: {batch_err}")
                    continue
            
            logger.info(f"Total stocks with valid data: {len(stocks)}")
            return stocks
        except Exception as e:
            logger.error(f"Error fetching stock list: {e}")
            return []

    def fetch_k_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Implementation for fetching historical K-line data via TDX-API.
        Using /api/kline-history or /api/kline
        """
        try:
            # 1. Standardize symbol format (some TDX-API endpoints prefer prefix)
            clean_symbol = symbol.lower()
            if not clean_symbol.startswith(('sh', 'sz')):
                if clean_symbol.startswith('6'):
                    clean_symbol = f"sh{clean_symbol}"
                else:
                    clean_symbol = f"sz{clean_symbol}"
            
            # 2. Convert dates from YYYY-MM-DD to YYYYMMDD
            s_date = start_date.replace("-", "")
            e_date = end_date.replace("-", "")
            
            url = f"{self.api_base_url}/api/kline-history"
            params = {
                "code": clean_symbol,
                "type": "day",
                "start_date": s_date,
                "end_date": e_date,
                "limit": 800
            }
            
            logger.info(f"Fetching K-data: {url} with params {params}")
            # Add timeout to prevent hanging
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            if data.get("code") != 0:
                # Try fallback without prefix if prefixed failed
                logger.warning(f"Prefixed code failed, trying raw code: {symbol}")
                params["code"] = symbol
                response = requests.get(url, params=params, timeout=10)
                data = response.json()
                
            if data.get("code") != 0:
                # Fallback 2: Try /api/kline (simpler endpoint)
                logger.warning(f"Kline-history failed, trying simple kline for: {clean_symbol}")
                url_simple = f"{self.api_base_url}/api/kline"
                params_simple = {"code": clean_symbol, "type": "day"}
                response = requests.get(url_simple, params=params_simple, timeout=5)
                data = response.json()
                
            if data.get("code") != 0:
                logger.error(f"All K-data attempts failed for {symbol}: {data.get('message')}")
                return pd.DataFrame()

            # Data in API is in 厘, need to convert to Yuan
            k_list = data.get("data", {}).get("List", [])
            formatted_data = []
            
            def get_val(obj, *keys):
                """Helper to get value from multiple possible case-sensitive keys."""
                for k in keys:
                    if k in obj: return obj[k]
                return 0

            for item in k_list:
                c_p = get_val(item, "Close", "close", "C", "c") / 1000.0
                
                def get_k_price(obj, keys, fallback):
                    val = get_val(obj, *keys)
                    if val == 0: return fallback
                    return val / 1000.0

                formatted_data.append({
                    "date": get_val(item, "Time", "time"),
                    "open": get_k_price(item, ["Open", "open", "O", "o"], c_p),
                    "close": c_p,
                    "high": get_k_price(item, ["High", "high", "H", "h"], c_p),
                    "low": get_k_price(item, ["Low", "low", "L", "l"], c_p),
                    "volume": get_val(item, "Volume", "volume", "V", "v"),
                    "amount": get_val(item, "Amount", "amount", "A", "a") / 1000.0
                })
            
            df = pd.DataFrame(formatted_data)
            if not df.empty:
                df['date'] = pd.to_datetime(df['date'])
                df.set_index('date', inplace=True)
                df.sort_index(inplace=True)
            return df
        except Exception as e:
            logger.error(f"Error fetching K-data for {symbol}: {e}")
            return pd.DataFrame()

from .database import Database

class SqliteDataFetcher(BaseDataFetcher):
    """
    Data fetcher that reads exclusively from SQLite database.
    Used for screening without real-time API calls.
    """
    def __init__(self, db: Database):
        self.db = db
        self.cache = {} # Cache for K-line data: symbol -> pd.DataFrame
        self.cache_start_date = None
        self.cache_end_date = None

    def prefetch_all(self, start_date: str, end_date: str):
        """
        Optimize screening by loading all necessary K-line data into memory at once.
        This avoids thousands of individual SQLite queries.
        If cache is already populated AND covers the requested date range, it will skip re-fetching.
        """
        # Check if cache covers the requested range
        # We need to ensure we have data AT LEAST from start_date to end_date
        # Note: String comparison works for ISO dates (YYYY-MM-DD)
        if self.cache and self.cache_start_date and self.cache_end_date:
            if start_date >= self.cache_start_date and end_date <= self.cache_end_date:
                logger.info(f"SQLITE: Cache range ({self.cache_start_date} -> {self.cache_end_date}) covers requested ({start_date} -> {end_date}). Skipping prefetch.")
                return
            else:
                logger.info(f"SQLITE: Cache range ({self.cache_start_date} -> {self.cache_end_date}) insufficient for requested ({start_date} -> {end_date}). Refetching...")

        logger.info(f"SQLITE: Prefetching ALL K-lines from {start_date} to {end_date}...")
        self.cache = {} # Clear existing cache
        df_all = self.db.get_all_klines(start_date, end_date)
        
        if not df_all.empty:
            # Group by symbol and populate cache
            grouped = df_all.groupby('symbol')
            for symbol, group in grouped:
                # Prepare the dataframe: drop symbol column, set date as index, sort
                clean_group = group.drop(columns=['symbol']).set_index('date').sort_index()
                self.cache[symbol] = clean_group
            
            # Update cache metadata
            self.cache_start_date = start_date
            self.cache_end_date = end_date
            logger.info(f"SQLITE: Successfully prefetched data for {len(self.cache)} symbols.")
        else:
            logger.warning("SQLITE: Prefetch returned no data. Check database content.")

    def fetch_stock_list(self) -> List[StockInfo]:
        """Fetch stock list from SQLite."""
        logger.info("SQLITE: Fetching stock list from local database...")
        stocks = self.db.get_all_stocks()
        if not stocks:
            logger.warning("SQLITE: No stock data found in SQLite. Please update data first.")
        else:
            logger.info(f"SQLITE: Loaded {len(stocks)} stocks from local database.")
        return stocks

    def fetch_k_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch K-line data from SQLite, using cache if available."""
        if symbol in self.cache:
            # logger.debug(f"SQLITE: Cache HIT for {symbol}")
            df = self.cache[symbol]
            # Filter by date and return a copy to avoid SettingWithCopyWarning in strategies
            return df[(df.index >= start_date) & (df.index <= end_date)].copy()
            
        # logger.debug(f"SQLITE: Cache MISS for {symbol}. Querying database...")
        df = self.db.get_klines(symbol, start_date, end_date)
        return df

class MockDataFetcher(BaseDataFetcher):
    """
    Mock implementation for testing without real HTTP API.
    """
    def fetch_stock_list(self) -> List[StockInfo]:
        import random
        stocks = []
        names = ["贵州茅台", "中国平安", "宁德时代", "招商银行", "五粮液", "长江电力", "兴业银行", "平安银行", "比亚迪", "格力电器"]
        symbols = [f"SH{600000+i}" for i in range(10)]
        for i in range(10):
            # Make one stock a limit-up stock for testing
            if i == 0:
                symbol = "SH600519"
                name = "贵州茅台"
                change_pct = 10.0
            else:
                symbol = symbols[i]
                name = names[i]
                change_pct = random.uniform(-10, 10)

            stocks.append(StockInfo(
                symbol=symbol,
                name=name,
                price=random.uniform(10, 2000),
                change_pct=change_pct,
                market="SH" if symbol.startswith("SH") or symbol.startswith("6") else "SZ",
                volume=random.uniform(1000, 100000),
                market_cap=random.uniform(100, 10000),
                pe_ratio=random.uniform(5, 100)
            ))
        return stocks

    def fetch_k_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        import numpy as np
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # If it's our test stock, make yesterday a limit-up day too
        if symbol == "SH600519":
            closes = []
            current_price = 100.0
            for _ in range(len(dates)):
                closes.append(current_price)
                current_price *= 1.1 # 10% increase each day for mock
            df = pd.DataFrame({
                'date': dates,
                'open': [c*0.9 for c in closes],
                'close': closes,
                'high': [c*1.05 for c in closes],
                'low': [c*0.85 for c in closes],
                'volume': np.random.uniform(1000, 5000, size=len(dates)),
            })
        else:
            df = pd.DataFrame({
                'date': dates,
                'open': np.random.uniform(100, 200, size=len(dates)),
                'close': np.random.uniform(100, 200, size=len(dates)),
                'high': np.random.uniform(100, 200, size=len(dates)),
                'low': np.random.uniform(100, 200, size=len(dates)),
                'volume': np.random.uniform(1000, 5000, size=len(dates)),
            })
        df.set_index('date', inplace=True)
        return df
