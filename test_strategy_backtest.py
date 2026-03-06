import sys
import os
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd
import polars as pl
from src.core.models import StockInfo
from src.strategies.example_strategy import MAConvergenceBreakoutStrategy
import math
import random

# 重定向输出到文件
sys.stdout = open('test_output_v2.txt', 'w', encoding='utf-8')
sys.stderr = sys.stdout

class TestMAConvergenceBreakoutStrategy(unittest.TestCase):
    def setUp(self):
        # 创建模拟数据
        dates = pd.date_range(start='2024-06-01', end='2024-12-31', freq='B')
        data = []
        for i, date in enumerate(dates):
            if i < 100: # 6月-10月: 横盘震荡
                base_price = 7.0 + math.sin(i/5) * 0.2
                vol = 50000 + random.randint(-10000, 10000)
            elif i < 110: # 10月中: 挖坑下跌
                base_price = 7.0 - (i-100)*0.05 # 跌到 6.5
                vol = 40000 # 缩量
            elif i < 115: # 10月底: 企稳
                base_price = 6.5
                vol = 30000 # 极致缩量
            elif i == 115: # 11月初: 启动日!
                base_price = 6.8 # 大涨
                vol = 150000 # 倍量
            else: # 拉升
                base_price = 6.8 + (i-115)*0.1
                vol = 100000

            data.append({
                'symbol': '000547',
                'date': date,
                'open': base_price * 0.99,
                'close': base_price,
                'high': base_price * 1.01,
                'low': base_price * 0.98,
                'volume': vol,
                'amount': vol * base_price
            })
        
        self.mock_df = pl.DataFrame(data)
        # 截取到启动日
        self.target_df = self.mock_df.head(116)
        
        self.mock_fetcher = MagicMock()
        self.strategy = MAConvergenceBreakoutStrategy(self.mock_fetcher)

    def test_screen_logic(self):
        # 绕过 data_fetcher，直接模拟 pl.concat 的结果
        # 因为 strategy.screen 里有一行: df = pl.concat(all_dfs).sort(["symbol", "date"])
        # 我们很难 mock 局部变量，所以我们直接 mock strategy.data_fetcher.cache
        # strategy 里的逻辑是:
        # if hasattr(self.data_fetcher, 'cache') and self.data_fetcher.cache:
        #    for symbol, df in self.data_fetcher.cache.items():
        #        ...
        
        # 构造一个符合 pandas 格式的 cache
        # Polars -> Pandas
        pandas_df = self.target_df.to_pandas()
        pandas_df.set_index('date', inplace=True)
        # 去掉 symbol 列，因为 cache 里 key 是 symbol
        if 'symbol' in pandas_df.columns:
            del pandas_df['symbol']
            
        self.mock_fetcher.cache = {'000547': pandas_df}
        
        print("DEBUG: Starting screen...", flush=True)
        results = self.strategy.screen([StockInfo(symbol='000547', name='航天发展', price=10.0)])
        
        print(f"DEBUG: Found {len(results)} results", flush=True)
        if results:
            for res in results:
                print(f"Match: {res.match_date}, Reason: {res.reason}, Data: {res.extra_data}", flush=True)
        else:
            print("No matches found. Debugging metrics...", flush=True)
            # 这里的 debug 逻辑同之前
            pdf = self.target_df
            
            # 手动计算 EXPMA
            expma12 = pdf.select(pl.col("close").ewm_mean(span=12, adjust=False)).to_series()[-1]
            expma50 = pdf.select(pl.col("close").ewm_mean(span=50, adjust=False)).to_series()[-1]
            
            # 手动计算 KDJ
            low_9 = pdf.select(pl.col("low").rolling_min(9)).to_series()
            high_9 = pdf.select(pl.col("high").rolling_max(9)).to_series()
            
            k_df = pdf.select([
                pl.col("close"),
                pl.col("low").rolling_min(9).alias("low_9"),
                pl.col("high").rolling_max(9).alias("high_9")
            ]).with_columns(
                ((pl.col("close") - pl.col("low_9")) / (pl.col("high_9") - pl.col("low_9")) * 100).fill_nan(50).alias("rsv")
            ).with_columns(
                pl.col("rsv").ewm_mean(com=2, adjust=False).alias("K")
            ).with_columns(
                pl.col("K").ewm_mean(com=2, adjust=False).alias("D")
            ).with_columns(
                (3 * pl.col("K") - 2 * pl.col("D")).alias("J")
            )
            
            last_row = k_df.tail(1).to_dicts()[0]
            prev_j = k_df["J"][-2]
            recent_j = k_df["J"].tail(5).to_list()
            min_j_5 = min(recent_j)
            
            print(f"EXPMA: 12={expma12:.2f}, 50={expma50:.2f}", flush=True)
            print(f"KDJ: K={last_row['K']:.2f}, D={last_row['D']:.2f}, J={last_row['J']:.2f}", flush=True)
            print(f"Prev J: {prev_j:.2f}, Min J(5): {min_j_5:.2f}", flush=True)

if __name__ == '__main__':
    unittest.main()
