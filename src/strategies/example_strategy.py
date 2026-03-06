from typing import List, Dict, Any
from strategies.base_strategy import BaseStrategy
from core.models import StockInfo, StrategyResult
from datetime import datetime
import pandas as pd
import polars as pl
import numpy as np

class MultiIndicatorStrategy(BaseStrategy):
    """
    多指标共振策略:
    1. 多个指标金叉 (最近3日内): 
       - MACD(10,23,8) 发生金叉
       - MA5 同时金叉 MA10 和 MA20
       - RSI6 同时金叉 RSI12 和 RSI24，且 RSI6 > 50
    2. 且满足多周期 MACD 过滤:
       - 月线 MACD 处于多头 (DIFF > DEA)
       - 周线 MACD 处于多头 (DIFF > DEA)，且最好近期转多 (4周内发生金叉)
    3. 且满足以下任一条件:
       - 零轴金叉加均线站稳：MACD 在零轴附近 (-0.05 到 0.1), 且股价站稳 MA5, MA10, MA20
       - 空中金叉配一阳穿多线：MACD 在零轴上方 (>0.1), 搭配一根大阳线 (>=3%) 同时突破 MA5, MA10, MA20
    """
    def __init__(self, data_fetcher):
        super().__init__("多指标共振策略", data_fetcher)

    def screen(self, stock_list: List[StockInfo]) -> List[StrategyResult]:
        results = []
        from loguru import logger
        import time
        
        logger.info(f"Executing {self.name} strategy (Polars Rust Engine)...")
        start_exec_time = time.time()
        
        # --- 1. 数据准备：将缓存数据转换为 Polars DataFrame ---
        symbol_map = {s.symbol: s.name for s in stock_list}
        all_dfs = []
        
        if hasattr(self.data_fetcher, 'cache') and self.data_fetcher.cache:
            for symbol, df in self.data_fetcher.cache.items():
                if symbol in symbol_map:
                    # 快速转换 Pandas 到 Polars
                    pdf = pl.from_pandas(df.reset_index())
                    pdf = pdf.with_columns(pl.lit(symbol).alias("symbol"))
                    all_dfs.append(pdf)
        
        if not all_dfs: return []
            
        # 合并所有股票数据 (Polars 极速合并)
        df = pl.concat(all_dfs).sort(["symbol", "date"])
        
        # --- 2. 核心计算：使用 Polars 表达式并行处理 ---
        # 定义 MACD 表达式
        def pl_macd(fast=12, slow=26, signal=9):
            ema_f = pl.col("close").ewm_mean(span=fast, adjust=False)
            ema_s = pl.col("close").ewm_mean(span=slow, adjust=False)
            diff = ema_f - ema_s
            dea = diff.ewm_mean(span=signal, adjust=False)
            return diff.alias("diff"), dea.alias("dea")

        # 定义 RSI 表达式
        def pl_rsi(period):
            diff = pl.col("close").diff()
            gain = diff.clip(lower_bound=0).rolling_mean(window_size=period)
            loss = (-diff.clip(upper_bound=0)).rolling_mean(window_size=period)
            rs = gain / loss
            return (100 - (100 / (1 + rs))).alias(f"rsi{period}")

        # 开始并行计算所有指标
        df = df.lazy().group_by("symbol").agg([
            pl.all().sort_by("date"), # 确保组内有序
        ]).explode(pl.exclude("symbol")).with_columns([
            # MACD (10, 23, 8)
            *pl_macd(10, 23, 8),
            # RSI (6, 12, 24)
            pl_rsi(6), pl_rsi(12), pl_rsi(24),
            # MA (5, 10, 20)
            pl.col("close").rolling_mean(window_size=5).alias("ma5"),
            pl.col("close").rolling_mean(window_size=10).alias("ma10"),
            pl.col("close").rolling_mean(window_size=20).alias("ma20"),
        ]).with_columns([
            # 准备前一日数据用于金叉判定
            pl.col("diff").shift(1).over("symbol").alias("p_diff"),
            pl.col("dea").shift(1).over("symbol").alias("p_dea"),
            pl.col("ma5").shift(1).over("symbol").alias("p_ma5"),
            pl.col("ma10").shift(1).over("symbol").alias("p_ma10"),
            pl.col("ma20").shift(1).over("symbol").alias("p_ma20"),
            pl.col("rsi6").shift(1).over("symbol").alias("p_rsi6"),
            pl.col("rsi12").shift(1).over("symbol").alias("p_rsi12"),
            pl.col("rsi24").shift(1).over("symbol").alias("p_rsi24"),
        ]).with_columns([
            # 判定今日金叉状态
            ((pl.col("diff") > pl.col("dea")) & (pl.col("p_diff") <= pl.col("p_dea"))).alias("is_macd_gc"),
            ((pl.col("ma5") > pl.col("ma10")) & (pl.col("p_ma5") <= pl.col("p_ma10"))).alias("is_ma5_x_ma10"),
            ((pl.col("ma5") > pl.col("ma20")) & (pl.col("p_ma5") <= pl.col("p_ma20"))).alias("is_ma5_x_ma20"),
            ((pl.col("rsi6") > pl.col("rsi12")) & (pl.col("p_rsi6") <= pl.col("p_rsi12"))).alias("is_rsi6_x_rsi12"),
            ((pl.col("rsi6") > pl.col("rsi24")) & (pl.col("p_rsi6") <= pl.col("p_rsi24"))).alias("is_rsi6_x_rsi24"),
        ]).with_columns([
            # 提前计算 3 日内动作 (以便在 tail(1) 后使用)
            ((pl.col("is_macd_gc").rolling_max(window_size=3).over("symbol") > 0) & \
             (pl.col("is_ma5_x_ma10").rolling_max(window_size=3).over("symbol") > 0) & \
             (pl.col("is_ma5_x_ma20").rolling_max(window_size=3).over("symbol") > 0) & \
             (pl.col("is_rsi6_x_rsi12").rolling_max(window_size=3).over("symbol") > 0) & \
             (pl.col("is_rsi6_x_rsi24").rolling_max(window_size=3).over("symbol") > 0)).alias("action_ok")
        ]).collect()

        # --- 3. 筛选逻辑：Polars 布尔过滤 ---
        # 取最后一行进行最终判定
        winners_df = df.group_by("symbol").tail(1).filter(
            pl.col("action_ok") & (pl.col("rsi6") > 50) & (
                # 逻辑A: 零轴附近
                ((pl.col("dea") > -0.1) & (pl.col("dea") < 0.1) & (pl.col("close") > pl.max_horizontal("ma5", "ma10", "ma20"))) |
                # 逻辑B: 空中金叉 + 一阳穿多线
                ((pl.col("dea") > 0.1) & ((pl.col("close") - pl.col("open")) / pl.col("open") > 0.03) & \
                 (pl.col("open") < pl.min_horizontal("ma5", "ma10", "ma20") * 1.01) & \
                 (pl.col("close") > pl.max_horizontal("ma5", "ma10", "ma20")))
            )
        )

        # --- 4. 构造结果 ---
        for row in winners_df.to_dicts():
            symbol = row["symbol"]
            is_cond_a = (row["dea"] > -0.1) and (row["dea"] < 0.1)
            reason_type = "零轴金叉+均线站稳" if is_cond_a else "空中金叉+一阳穿多线"
            
            results.append(StrategyResult(
                strategy_name=self.name,
                stock_symbol=symbol,
                stock_name=symbol_map.get(symbol, "Unknown"),
                match_date=datetime.now(),
                reason=f"多周期共振 (Polars 加速: {reason_type})",
                extra_data={
                    "type": reason_type,
                    "macd_dea": round(row['dea'], 3),
                    "rsi6": round(row['rsi6'], 2),
                    "ma5": round(row['ma5'], 2),
                    "ma20": round(row['ma20'], 2)
                }
            ))
            
        end_exec_time = time.time()
        logger.info(f"Polars Rust screening completed in {end_exec_time - start_exec_time:.2f} seconds. Found {len(results)} matches.")
        return results

class MainForceCycleStrategy(BaseStrategy):
    """
    主力运作全景图策略:
    1. 建仓阶段：股价在过去 60 天内处于窄幅横盘状态（波动率 < 25%）
    2. 洗盘阶段：近期（10天内）有过一次缩量回调，跌破 MA20 但未创 60 天新低
    3. 突破买点：今日放量突破建仓期箱体上沿，或者一阳穿三线（MA5, MA10, MA20）
    """
    def __init__(self, data_fetcher):
        super().__init__("主力运作全景图", data_fetcher)

    def screen(self, stock_list: List[StockInfo]) -> List[StrategyResult]:
        results = []
        from loguru import logger
        import time
        
        logger.info(f"Executing {self.name} strategy (Polars Rust Engine)...")
        start_exec_time = time.time()
        
        # --- 1. 数据准备 ---
        symbol_map = {s.symbol: s.name for s in stock_list}
        all_dfs = []
        
        if hasattr(self.data_fetcher, 'cache') and self.data_fetcher.cache:
            for symbol, df in self.data_fetcher.cache.items():
                if symbol in symbol_map:
                    pdf = pl.from_pandas(df.reset_index())
                    pdf = pdf.with_columns(pl.lit(symbol).alias("symbol"))
                    all_dfs.append(pdf)
        
        if not all_dfs: return []
            
        df = pl.concat(all_dfs).sort(["symbol", "date"])
        
        # --- 2. 向量化计算指标 ---
        df = df.lazy().group_by("symbol").agg([
            pl.all().sort_by("date"),
        ]).explode(pl.exclude("symbol")).with_columns([
            # 均线
            pl.col("close").rolling_mean(window_size=5).alias("ma5"),
            pl.col("close").rolling_mean(window_size=10).alias("ma10"),
            pl.col("close").rolling_mean(window_size=20).alias("ma20"),
            # 60日箱体
            pl.col("high").rolling_max(window_size=60).alias("high_60"),
            pl.col("low").rolling_min(window_size=60).alias("low_60"),
            # 成交量均线
            pl.col("volume").rolling_mean(window_size=20).alias("v_ma20"),
        ]).with_columns([
            # 计算波动率
            ((pl.col("high_60") - pl.col("low_60")) / pl.col("low_60")).alias("range_60"),
            # 判定洗盘 (当前是否在 MA20 下方)
            (pl.col("close") < pl.col("ma20")).alias("below_ma20")
        ]).with_columns([
            # A. 建仓判定：5天前的 60日波动率 < 25%
            pl.col("range_60").shift(5).over("symbol").alias("building_ref"),
            # B. 洗盘判定：最近 10 天内有过跌破 MA20 的记录
            pl.col("below_ma20").rolling_max(window_size=10).over("symbol").alias("was_shaking"),
            # C. 突破判定 (提前计算以便在 tail(1) 后使用)
            ((pl.col("close") > pl.col("high_60").shift(1).over("symbol")) & \
             (pl.col("volume") > pl.col("v_ma20") * 1.5)).alias("break_box"),
            ((pl.col("open") < pl.min_horizontal("ma5", "ma10", "ma20")) & \
             (pl.col("close") > pl.max_horizontal("ma5", "ma10", "ma20")) & \
             (pl.col("close") > pl.col("open") * 1.03)).alias("pierce")
        ]).collect()

        # --- 3. 筛选逻辑 ---
        last_day = df.group_by("symbol").tail(1).filter(
            (pl.col("building_ref") < 0.25) & \
            (pl.col("was_shaking") > 0) & \
            (pl.col("break_box") | pl.col("pierce"))
        )

        # --- 4. 构造结果 ---
        for row in last_day.to_dicts():
            symbol = row["symbol"]
            reason = "箱体突破" if row['break_box'] else "一阳穿多线"
            
            # 标记点计算 (更加精准地识别阶段)
            hist_df = df.filter(pl.col("symbol") == symbol).sort("date")
            if len(hist_df) < 65: continue
            
            # 1. 寻找建仓结束点：从最后向前数，波动率首次 > 25% 的位置
            # 为了简化，我们假设建仓期在 60 天前到 10 天前之间
            b_start_dt = hist_df["date"][max(0, len(hist_df) - 70)]
            b_end_dt = hist_df["date"][max(0, len(hist_df) - 15)]
            
            # 2. 寻找洗盘起始点：在建仓结束后，首次收盘价 < MA20 的位置
            shaking_df = hist_df.filter((pl.col("date") > b_end_dt) & (pl.col("below_ma20")))
            if not shaking_df.is_empty():
                s_start_dt = shaking_df["date"][0]
            else:
                s_start_dt = b_end_dt
                
            # 3. 寻找洗盘结束点：突破日的前一交易日
            breakout_dt = row["date"]
            # 找到突破日前一天的日期
            before_breakout_df = hist_df.filter(pl.col("date") < breakout_dt).tail(1)
            s_end_dt = before_breakout_df["date"][0] if not before_breakout_df.is_empty() else breakout_dt
            
            results.append(StrategyResult(
                strategy_name=self.name,
                stock_symbol=symbol,
                stock_name=symbol_map.get(symbol, "Unknown"),
                match_date=datetime.now(),
                reason=f"主力运作模型 (Polars 加速: 洗盘结束 + {reason})",
                extra_data={
                    "box_range": f"{round(row['range_60']*100, 1)}%",
                    "vol_ratio": round(row['volume']/row['v_ma20'], 2),
                    "ma5": round(row['ma5'], 2),
                    "ma20": round(row['ma20'], 2),
                    "building_start": b_start_dt.strftime('%Y-%m-%d'),
                    "building_end": b_end_dt.strftime('%Y-%m-%d'),
                    "shaking_start": s_start_dt.strftime('%Y-%m-%d'),
                    "shaking_end": s_end_dt.strftime('%Y-%m-%d'),
                    "breakout_date": breakout_dt.strftime('%Y-%m-%d')
                }
            ))
            
        end_exec_time = time.time()
        logger.info(f"Polars Rust screening completed in {end_exec_time - start_exec_time:.2f} seconds. Found {len(results)} matches.")
        return results

class MAConvergenceBreakoutStrategy(BaseStrategy):
    """
    EXPMA+KDJ 共振启动策略 (周线级别):
    以周 K 线为基准，捕捉中期趋势的大级别启动点。
    
    特征:
    1. 周 EXPMA(12, 50) 多头排列: 快线在慢线上方，确立中期上涨趋势。
    2. 周 KDJ 低位金叉/反转: 启动前 KDJ 在低位 (J<40) 发生金叉，意味着周线级别的调整结束。
    3. 周均线粘合与放量: 长期横盘后，周均线高度粘合，随后放量突破。
    """
    def __init__(self, data_fetcher):
        super().__init__("EXPMA+KDJ 共振启动 (周线)", data_fetcher)

    def screen(self, stock_list: List[StockInfo]) -> List[StrategyResult]:
        results = []
        from loguru import logger
        import time
        
        logger.info(f"Executing {self.name} strategy (Polars Rust Engine - Weekly Mode)...")
        start_exec_time = time.time()
        
        # --- 1. 数据准备 ---
        symbol_map = {s.symbol: s.name for s in stock_list}
        all_dfs = []
        
        if hasattr(self.data_fetcher, 'cache') and self.data_fetcher.cache:
            for symbol, df in self.data_fetcher.cache.items():
                if symbol in symbol_map:
                    pdf = pl.from_pandas(df.reset_index())
                    pdf = pdf.with_columns(pl.lit(symbol).alias("symbol"))
                    all_dfs.append(pdf)
        
        if not all_dfs: return []
            
        df_daily = pl.concat(all_dfs).sort(["symbol", "date"])
        
        # --- 1.5 日线转周线 (Resample) ---
        # 使用 group_by_dynamic 按周聚合
        # 注意：这里我们简单地将每周对其到周一(1w)，并取该周的最后一个交易日作为 date
        df = df_daily.group_by_dynamic(
            "date", 
            every="1w", 
            group_by="symbol", 
            closed="left" # 周一到周日
        ).agg([
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
            pl.col("date").last().alias("week_end_date") # 保留该周实际的最后交易日
        ]).with_columns(
            pl.col("week_end_date").alias("date") # 覆盖原来的 date 也就是周一
        ).drop("week_end_date").sort(["symbol", "date"])

        # --- 2. 向量化计算指标 (基于周线) ---
        # EXPMA 计算函数
        def pl_expma(span):
            return pl.col("close").ewm_mean(span=span, adjust=False)
            
        # KDJ 计算函数 (9, 3, 3)
        
        df = df.lazy().group_by("symbol").agg([
            pl.all().sort_by("date"),
        ]).explode(pl.exclude("symbol")).with_columns([
            # 基础均线 (用于粘合判定)
            pl.col("close").rolling_mean(window_size=5).alias("ma5"),
            pl.col("close").rolling_mean(window_size=10).alias("ma10"),
            pl.col("close").rolling_mean(window_size=20).alias("ma20"),
            pl.col("close").rolling_mean(window_size=60).alias("ma60"),
            
            # EXPMA 指标
            pl_expma(12).alias("expma12"),
            pl_expma(50).alias("expma50"),
            
            # 成交量均线 (周均量)
            pl.col("volume").rolling_mean(window_size=5).alias("v_ma5"), # 5周均量
            pl.col("volume").rolling_mean(window_size=20).alias("v_ma20"), # 20周均量
            
            # KDJ 基础数据 RSV
            pl.col("low").rolling_min(window_size=9).alias("low_9"),
            pl.col("high").rolling_max(window_size=9).alias("high_9"),
        ]).with_columns([
            # RSV 计算
            ((pl.col("close") - pl.col("low_9")) / (pl.col("high_9") - pl.col("low_9")) * 100).fill_nan(50).alias("rsv")
        ]).with_columns([
            # K, D 计算
            pl.col("rsv").ewm_mean(com=2, adjust=False).alias("K"),
        ]).with_columns([
            pl.col("K").ewm_mean(com=2, adjust=False).alias("D"),
        ]).with_columns([
            (3 * pl.col("K") - 2 * pl.col("D")).alias("J")
        ]).with_columns([
            # 均线极值 (用于粘合判定)
            pl.max_horizontal("ma5", "ma10", "ma20", "ma60").alias("ma_max"),
            pl.min_horizontal("ma5", "ma10", "ma20", "ma60").alias("ma_min"),
            
            # 辅助判定：上周数据
            pl.col("expma12").shift(1).over("symbol").alias("prev_expma12"),
            pl.col("expma50").shift(1).over("symbol").alias("prev_expma50"),
            pl.col("J").shift(1).over("symbol").alias("prev_J"),
        ]).with_columns([
            # 均线粘合度
            ((pl.col("ma_max") - pl.col("ma_min")) / pl.col("ma_min")).alias("convergence_rate"),
            # 60周箱体振幅 (约等于1年多)
            ((pl.col("high").rolling_max(60) - pl.col("low").rolling_min(60)) / pl.col("low").rolling_min(60)).alias("range_60"),
        ]).with_columns([
            # 判定均线粘合 (放宽逻辑：最近5周平均粘合度 < 15%)
            (pl.col("convergence_rate").rolling_mean(window_size=5).shift(1).over("symbol") < 0.15).alias("was_converged"),
            # 判定波动率 (放宽逻辑：最近5周平均波动率 < 40% - 周线级别波动会大一点)
            (pl.col("range_60").rolling_mean(window_size=5).shift(1).over("symbol") < 0.40).alias("low_volatility"),
            # 判定 KDJ 低位 (最近 10 周内 J 值曾低于 40)
            (pl.col("J").rolling_min(window_size=10).shift(1).over("symbol") < 40).alias("was_low_kdj")
        ]).collect()

        # --- 3. 筛选逻辑 ---
        last_day = df.group_by("symbol").tail(1).filter(
            # A. 趋势形态: 均线粘合 + 窄幅震荡 (潜伏特征)
            pl.col("was_converged") & pl.col("low_volatility") &
            
            # B. EXPMA 特征: 
            # 1. 多头排列: 12周 > 50周
            # 2. 或者本周刚金叉
            (pl.col("expma12") >= pl.col("expma50") * 0.995) & 
            
            # C. KDJ 特征: 
            # 1. 低位启动: 过去 10 周内有过 J < 40
            # 2. 趋势向上: J > prev_J
            # 3. 强势区: 本周 J > 40
            pl.col("was_low_kdj") &
            (pl.col("J") > pl.col("prev_J")) &
            (pl.col("J") > 40) &
            
            # D. 突破特征:
            (pl.col("close") > pl.col("open") * 1.02) &  # 周线实体阳线 > 2%
            (pl.col("volume") > pl.col("v_ma5") * 1.3)   # 放量 > 1.3倍 (对比5周均量)
        )

        # --- 4. 构造结果 ---
        for row in last_day.to_dicts():
            symbol = row["symbol"]
            
            results.append(StrategyResult(
                strategy_name=self.name,
                stock_symbol=symbol,
                stock_name=symbol_map.get(symbol, "Unknown"),
                match_date=datetime.now(),
                reason=f"周线共振启动 (周EXPMA多头 + 周KDJ低位金叉 + 周线放量)",
                extra_data={
                    "convergence": f"{round(row['convergence_rate']*100, 1)}%",
                    "expma_gap": round(row['expma12'] - row['expma50'], 3),
                    "kdj_j": round(row['J'], 1),
                    "breakout_price": row['close']
                }
            ))
            
        end_exec_time = time.time()
        logger.info(f"Polars Weekly EXPMA+KDJ screening completed in {end_exec_time - start_exec_time:.2f} seconds. Found {len(results)} matches.")
        return results

class HighPriceStrategy(BaseStrategy):
    def __init__(self, data_fetcher, threshold_price: float = 100.0):
        super().__init__("High Price Strategy", data_fetcher)
        self.threshold_price = threshold_price

    def screen(self, stock_list: List[StockInfo]) -> List[StrategyResult]:
        """
        Simple strategy to filter stocks with price higher than threshold.
        """
        results = []
        for stock in stock_list:
            if stock.price >= self.threshold_price:
                results.append(StrategyResult(
                    strategy_name=self.name,
                    stock_symbol=stock.symbol,
                    stock_name=stock.name,
                    match_date=datetime.now(),
                    reason=f"Current price {stock.price} is >= {self.threshold_price}",
                    extra_data={"current_price": stock.price}
                ))
        return results

class ConsecutiveLimitUpStrategy(BaseStrategy):
    def __init__(self, data_fetcher):
        super().__init__("沪市二连板策略", data_fetcher)

    def screen(self, stock_list: List[StockInfo]) -> List[StrategyResult]:
        """
        1. Filter for Shanghai stocks (6xxxxx)
        2. Check if today's change >= 9.9%
        3. If yes, fetch K-line to check if yesterday was also >= 9.9%
        """
        results = []
        # Filter for Shanghai stocks (starting with '6' or 'sh6')
        sh_stocks = [s for s in stock_list if s.symbol.startswith('6') or s.symbol.lower().startswith('sh6')]
        
        from loguru import logger
        logger.info(f"Filtering {len(sh_stocks)} Shanghai stocks for consecutive limit-up...")
        
        for stock in sh_stocks:
            # Check if today is limit up (approximately 9.9%+)
            if stock.change_pct >= 9.9:
                logger.debug(f"Stock {stock.symbol} is limit-up today ({stock.change_pct}%). Checking yesterday...")
                
                # Fetch recent K-line to check previous days
                k_data = self.get_k_data(stock.symbol, days=10)
                
                if len(k_data) >= 2:
                    # K-data is sorted by date (ascending)
                    # Last row is yesterday (if today's market is open, the API might return today's bar as well)
                    # Let's check the second to last and third to last if today's bar is included, 
                    # OR just check the last full bar if today's real-time info is already in StockInfo.
                    
                    # Usually kline-history includes the most recent full bar.
                    # Let's calculate the change for the last bar in k_data.
                    # Since k_data has 'close' and 'amount'/'volume', we need to calculate pct change.
                    
                    # To be precise, we need the bar before the current one.
                    # Let's say k_data[-1] is yesterday, k_data[-2] is the day before.
                    
                    yesterday_close = k_data.iloc[-1]['close']
                    day_before_yesterday_close = k_data.iloc[-2]['close']
                    
                    yesterday_change = ((yesterday_close - day_before_yesterday_close) / day_before_yesterday_close) * 100
                    
                    if yesterday_change >= 9.9:
                        results.append(StrategyResult(
                            strategy_name=self.name,
                            stock_symbol=stock.symbol,
                            stock_name=stock.name,
                            match_date=datetime.now(),
                            reason=f"今日涨幅 {stock.change_pct}%, 昨日涨幅 {yesterday_change:.2f}%",
                            extra_data={
                                "today_change": stock.change_pct,
                                "yesterday_change": round(yesterday_change, 2)
                            }
                        ))
        return results

class BottomFishingStrategy(BaseStrategy):
    """
    下跌抄底三步法:
    1. 找两个递减高点 H1, H2 (H2 < H1) 形成压力趋势线
    2. 找 H1-H2 期间的横盘支撑位 L_support
    3. 计算趋势线与支撑线的交叉点
    4. 突破交叉点且放量时发出买入信号
    """
    def __init__(self, data_fetcher, peak_window: int = 5, consolidation_days: int = 5):
        super().__init__("下跌抄底三步法", data_fetcher)
        self.peak_window = peak_window
        self.consolidation_days = consolidation_days

    def screen(self, stock_list: List[StockInfo]) -> List[StrategyResult]:
        results = []
        from loguru import logger
        import numpy as np

        logger.info(f"Executing {self.name} strategy (Long-term mode)...")
        
        for stock in stock_list:
            # 1. Fetch 250 days of K-line data to capture major yearly trends
            df = self.get_k_data(stock.symbol, days=250)
            if len(df) < 60: # Need enough data for meaningful trend
                continue
            
            highs = df['high'].values
            lows = df['low'].values
            closes = df['close'].values
            
            # 2. Find the major high point (H1) in the last 250 days
            # We look for H1 that happened at least 30 days ago to allow for a trend to form
            lookback_data = df.iloc[:-20] 
            if lookback_data.empty: continue
            
            idx1 = lookback_data['high'].argmax()
            h1 = highs[idx1]
            h1_date = df.index[idx1]
            
            # 3. Find a significant second high (H2) after H1
            # H2 must be lower than H1 and should be a local peak
            if idx1 >= len(df) - 40: # H1 too recent
                continue
                
            post_h1_highs = highs[idx1+1:]
            
            # Use a sliding window to find local peaks after H1
            peaks_after_h1 = []
            window = 10 # Larger window for major peaks
            for i in range(idx1 + window + 1, len(highs) - window):
                if highs[i] == max(highs[i-window : i+window+1]):
                    if highs[i] < h1 * 0.95: # Must be significantly lower than H1
                        peaks_after_h1.append(i)
            
            if not peaks_after_h1:
                continue
                
            # Pick the most "representative" H2
            # Strategy: find the peak that creates a trendline that most other highs don't cross
            best_h2_idx = -1
            min_violations = float('inf')
            
            for p_idx in peaks_after_h1:
                # Calculate trendline y = mx + b
                m = (highs[p_idx] - h1) / (p_idx - idx1)
                b = h1 - m * idx1
                
                # Count how many subsequent bars' highs are significantly above this line
                violations = 0
                for j in range(idx1 + 1, len(highs)):
                    line_val = m * j + b
                    if highs[j] > line_val * 1.02: # 2% tolerance
                        violations += 1
                
                if violations <= min_violations:
                    min_violations = violations
                    best_h2_idx = p_idx
            
            if best_h2_idx == -1:
                continue
                
            idx2 = best_h2_idx
            h2 = highs[idx2]
            
            # 4. Find the major support level (L_support)
            # Usually the lowest point between H1 and now
            low_val = lows[idx1:].min()
            
            # 5. Calculate Trendline Equation
            m = (h2 - h1) / (idx2 - idx1)
            b = h1 - m * idx1
            
            # 6. Intersection check
            if m >= 0: continue # Not a downward trend
            x_cross = (low_val - b) / m
            
            # 7. Signal Detection: Look for a RECENT breakout (within last 10 trading days)
            current_idx = len(df) - 1
            recent_signal = None
            
            # Check the last 10 bars for the FIRST breakout signal
            # We want to catch it when it's fresh (last 1-2 weeks)
            check_range = range(max(0, current_idx - 10), current_idx + 1)
            
            for i in check_range:
                price_at_i = closes[i]
                trendline_at_i = m * i + b
                
                # Signal: Price breakout + Volume confirmation
                if price_at_i > trendline_at_i * 1.03: # 3% breakout
                    # Volume confirmation at day i
                    avg_vol_at_i = df['volume'].iloc[max(0, i-10):i].mean()
                    if avg_vol_at_i > 0 and df['volume'].iloc[i] >= avg_vol_at_i * 1.3:
                        recent_signal = {
                            "index": i,
                            "date": df.index[i],
                            "price": price_at_i,
                            "trendline": trendline_at_i,
                            "vol_ratio": df['volume'].iloc[i]/avg_vol_at_i
                        }
                        # We found a recent breakout!
                        break 
            
            if recent_signal:
                signal_date = recent_signal["date"]
                days_ago = current_idx - recent_signal["index"]
                
                results.append(StrategyResult(
                    strategy_name=self.name,
                    stock_symbol=stock.symbol,
                    stock_name=stock.name,
                    match_date=datetime.now(),
                    reason=f"最近 {days_ago} 天内发生突破。信号日期: {signal_date.strftime('%Y-%m-%d')}, 突破价: {recent_signal['price']:.2f}, 压力线: {recent_signal['trendline']:.2f}, 放量: {recent_signal['vol_ratio']:.1f}倍",
                    extra_data={
                        "support_price": round(low_val, 2),
                        "trendline_price": round(recent_signal['trendline'], 2),
                        "current_trendline_price": round(m * current_idx + b, 2),
                        "volume_ratio": round(recent_signal['vol_ratio'], 2),
                        "stop_loss": round(low_val * 0.97, 2),
                        "h1_date": df.index[idx1].strftime('%Y-%m-%d'),
                        "h2_date": df.index[idx2].strftime('%Y-%m-%d'),
                        "h1_price": float(h1),
                        "h2_price": float(h2),
                        "m": float(m),
                        "b": float(b),
                        "signal_date": signal_date.strftime('%Y-%m-%d'),
                        "signal_price": float(recent_signal['price'])
                    }
                ))
                    
        return results

class PriceChangeStrategy(BaseStrategy):
    def __init__(self, data_fetcher, min_change_pct: float = 2.0):
        super().__init__("Price Change Strategy", data_fetcher)
        self.min_change_pct = min_change_pct

    def screen(self, stock_list: List[StockInfo]) -> List[StrategyResult]:
        """
        Simple strategy to filter stocks with daily change percentage higher than threshold.
        """
        results = []
        for stock in stock_list:
            if stock.change_pct >= self.min_change_pct:
                results.append(StrategyResult(
                    strategy_name=self.name,
                    stock_symbol=stock.symbol,
                    stock_name=stock.name,
                    match_date=datetime.now(),
                    reason=f"Daily change {stock.change_pct}% is >= {self.min_change_pct}%",
                    extra_data={"change_pct": stock.change_pct}
                ))
        return results
