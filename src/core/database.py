import sqlite3
import pandas as pd
from typing import List, Optional, Dict, Any
from core.models import StockInfo
from loguru import logger
import os

class Database:
    def __init__(self, db_path: str = "data/stock_data.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _get_connection(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        """Initialize tables for stocks and K-lines."""
        with self._get_connection() as conn:
            # Table for stock list snapshot
            conn.execute("""
                CREATE TABLE IF NOT EXISTS stocks (
                    symbol TEXT PRIMARY KEY,
                    name TEXT,
                    price REAL,
                    open REAL,
                    high REAL,
                    low REAL,
                    change_pct REAL,
                    market TEXT,
                    volume REAL,
                    amount REAL,
                    market_cap REAL,
                    pe_ratio REAL,
                    last_update_date TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Table for K-line data
            conn.execute("""
                CREATE TABLE IF NOT EXISTS klines (
                    symbol TEXT,
                    date TEXT,
                    open REAL,
                    close REAL,
                    high REAL,
                    low REAL,
                    volume REAL,
                    amount REAL,
                    PRIMARY KEY (symbol, date)
                )
            """)

            # Table for metadata (sync timestamps)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Table for historical screening results
            conn.execute("""
                CREATE TABLE IF NOT EXISTS screening_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_name TEXT,
                    strategy_name TEXT,
                    stock_count INTEGER,
                    results_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Migration: Add columns to stocks if not exists
            migration_columns = [
                ("open", "REAL"),
                ("high", "REAL"),
                ("low", "REAL"),
                ("amount", "REAL"),
                ("last_update_date", "TEXT")
            ]
            for col_name, col_type in migration_columns:
                try:
                    conn.execute(f"ALTER TABLE stocks ADD COLUMN {col_name} {col_type}")
                except sqlite3.OperationalError:
                    pass # Column already exists
            
            conn.commit()

    def save_screening_history(self, project_name: str, strategy_name: str, stock_count: int, results_json: str):
        """Save historical screening results."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO screening_history (project_name, strategy_name, stock_count, results_json)
                VALUES (?, ?, ?, ?)
            """, (project_name, strategy_name, stock_count, results_json))
            conn.commit()

    def get_screening_history_list(self) -> List[Dict[str, Any]]:
        """Get list of historical screening results."""
        with self._get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM screening_history ORDER BY created_at DESC")
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def get_screening_history_by_id(self, history_id: int) -> Optional[Dict[str, Any]]:
        """Get historical screening results by ID."""
        with self._get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM screening_history WHERE id = ?", (history_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def delete_screening_history(self, history_id: int):
        """Delete historical screening results by ID."""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM screening_history WHERE id = ?", (history_id,))
            conn.commit()

    def set_metadata(self, key: str, value: str):
        """Set a metadata value."""
        with self._get_connection() as conn:
            conn.execute("INSERT OR REPLACE INTO metadata (key, value, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP)", (key, value))
            conn.commit()

    def get_metadata(self, key: str) -> Optional[str]:
        """Get a metadata value."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM metadata WHERE key = ?", (key,))
            res = cursor.fetchone()
            return res[0] if res else None

    def save_stocks(self, stocks: List[StockInfo]):
        """Save or update stock list (Upsert)."""
        with self._get_connection() as conn:
            for s in stocks:
                conn.execute("""
                    INSERT OR REPLACE INTO stocks 
                    (symbol, name, price, open, high, low, change_pct, market, volume, amount, market_cap, pe_ratio, last_update_date, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """, (s.symbol, s.name, s.price, s.open, s.high, s.low, s.change_pct, s.market, s.volume, s.amount, s.market_cap, s.pe_ratio, s.last_update_date))
            conn.commit()

    def get_all_stocks(self) -> List[StockInfo]:
        """Read all stocks from database."""
        with self._get_connection() as conn:
            df = pd.read_sql_query("SELECT * FROM stocks", conn)
            stocks = []
            for _, row in df.iterrows():
                stocks.append(StockInfo(
                    symbol=row['symbol'],
                    name=row['name'],
                    price=row['price'],
                    open=row['open'],
                    high=row['high'],
                    low=row['low'],
                    change_pct=row['change_pct'],
                    market=row['market'],
                    volume=row['volume'],
                    amount=row['amount'],
                    market_cap=row['market_cap'],
                    pe_ratio=row['pe_ratio'],
                    last_update_date=row['last_update_date']
                ))
            return stocks

    def save_klines(self, symbol: str, df: pd.DataFrame):
        """Save K-line data for a specific stock using batch insertion (Upsert)."""
        if df.empty:
            return
        
        data_to_save = df.copy()
        if 'symbol' not in data_to_save.columns:
            data_to_save['symbol'] = symbol
        
        if data_to_save.index.name == 'date' or isinstance(data_to_save.index, pd.DatetimeIndex):
            data_to_save = data_to_save.reset_index()
            
        if pd.api.types.is_datetime64_any_dtype(data_to_save['date']):
            data_to_save['date'] = data_to_save['date'].dt.strftime('%Y-%m-%d')

        # Prepare records for executemany
        records = []
        for _, row in data_to_save.iterrows():
            records.append((
                symbol, 
                row['date'], 
                row['open'], 
                row['close'], 
                row['high'], 
                row['low'], 
                row['volume'], 
                row.get('amount', 0)
            ))

        with self._get_connection() as conn:
            conn.executemany("""
                INSERT OR REPLACE INTO klines (symbol, date, open, close, high, low, volume, amount)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, records)
            conn.commit()

    def get_klines(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Read K-line data from database."""
        with self._get_connection() as conn:
            query = "SELECT * FROM klines WHERE symbol = ? AND date BETWEEN ? AND ? ORDER BY date ASC"
            df = pd.read_sql_query(query, conn, params=(symbol, start_date, end_date))
            if not df.empty:
                df['date'] = pd.to_datetime(df['date'])
                df.set_index('date', inplace=True)
            return df

    def get_all_klines(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Read K-line data for all stocks from database in a date range."""
        with self._get_connection() as conn:
            query = "SELECT * FROM klines WHERE date BETWEEN ? AND ? ORDER BY symbol, date ASC"
            df = pd.read_sql_query(query, conn, params=(start_date, end_date))
            if not df.empty:
                df['date'] = pd.to_datetime(df['date'])
            return df

    def clear_invalid_today_data(self, date_str: str):
        """Delete K-line records where price data is zero for a specific date."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM klines WHERE date = ? AND (open = 0 OR high = 0 OR low = 0)", 
                (date_str,)
            )
            count = cursor.rowcount
            conn.commit()
            return count

    def get_last_kline_date(self, symbol: str) -> Optional[str]:
        """Get the latest K-line date for incremental update."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT MAX(date) FROM klines WHERE symbol = ?", (symbol,))
            res = cursor.fetchone()
            return res[0] if res and res[0] else None
