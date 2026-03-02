from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime

class StockInfo(BaseModel):
    symbol: str
    name: str
    price: float
    change_pct: float
    market: str  # e.g., 'SZ', 'SH'
    volume: Optional[float] = None
    amount: Optional[float] = None
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    market_cap: Optional[float] = None
    pe_ratio: Optional[float] = None
    last_update_date: Optional[str] = None # 'YYYY-MM-DD' from market quote
    # Add other common fields here

class StrategyResult(BaseModel):
    strategy_name: str
    stock_symbol: str
    stock_name: str
    match_date: datetime
    reason: str
    extra_data: Optional[Dict[str, Any]] = None
