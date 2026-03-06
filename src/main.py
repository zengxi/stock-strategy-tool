import streamlit as st
import pandas as pd
import sys
import os
import json
from datetime import datetime

# Add current directory to sys.path to handle absolute imports correctly
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from core.data_fetcher import MockDataFetcher, HttpDataFetcher, SqliteDataFetcher
from core.database import Database
from core.data_manager import DataManager
from core.engine import StockScreeningEngine
from strategies.example_strategy import (
    HighPriceStrategy, 
    PriceChangeStrategy, 
    ConsecutiveLimitUpStrategy, 
    BottomFishingStrategy,
    MultiIndicatorStrategy,
    MainForceCycleStrategy,
    MAConvergenceBreakoutStrategy
)
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page Config
st.set_page_config(page_title="A股选股工具", layout="wide")

# 简单调整侧边栏宽度，确保历史记录不折行
st.markdown("""
<style>
    [data-testid="stSidebar"] {
        width: 450px !important;
    }
    /* 强制侧边栏按钮文字不换行，溢出时显示省略号 */
    [data-testid="stSidebar"] .stButton button div p {
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("📈 A股选股工具")

# Initialize database
@st.cache_resource
def get_database():
    return Database()

db = get_database()

# Sidebar for configuration
st.sidebar.header("数据源配置")
data_source = st.sidebar.selectbox("选择数据源", ["SQLite数据库 (推荐)", "HTTP实时接口", "Mock数据 (演示)"])

# Common API URL input
api_url = st.sidebar.text_input("API Base URL", "http://127.0.0.1:8080")

# Cache HttpDataFetcher to avoid recreating it unless URL changes
if 'http_fetcher' not in st.session_state or st.session_state.get('api_url') != api_url:
    st.session_state['http_fetcher'] = HttpDataFetcher(api_base_url=api_url)
    st.session_state['api_url'] = api_url

http_fetcher = st.session_state['http_fetcher']
data_manager = DataManager(http_fetcher, db)

if data_source == "SQLite数据库 (推荐)":
    # Persist SqliteDataFetcher in session state to keep the K-line cache
    if 'sqlite_fetcher' not in st.session_state:
        st.session_state['sqlite_fetcher'] = SqliteDataFetcher(db)
    fetcher = st.session_state['sqlite_fetcher']
elif data_source == "HTTP实时接口":
    fetcher = http_fetcher
else:
    fetcher = MockDataFetcher()

# Data Management Section in Sidebar
st.sidebar.divider()
st.sidebar.header("数据同步管理")

# Display last sync times
last_stock_sync = db.get_metadata("last_stock_sync") or "从未同步"
last_kline_sync = db.get_metadata("last_kline_sync") or "从未同步"

st.sidebar.caption(f"📅 股票列表上次同步: {last_stock_sync}")
st.sidebar.caption(f"📅 K线数据上次同步: {last_kline_sync}")

if st.sidebar.button("同步股票列表 (增量)"):
    with st.spinner("正在同步全市场股票列表..."):
        success, count = data_manager.sync_stock_list()
        if success:
            st.sidebar.success(f"同步成功: {count} 只股票")
            st.rerun() # Refresh to update timestamp
        else:
            st.sidebar.error("同步失败，请检查 API 状态")

if st.sidebar.button("同步全 market K 线 (增量)"):
    st.sidebar.info("💡 系统支持自动补齐缺失数据（断点续传），即使漏掉几天也没关系。")
    progress_bar = st.sidebar.progress(0)
    status_text = st.sidebar.empty()
    
    def update_progress(current, total):
        progress = current / total
        progress_bar.progress(progress)
        status_text.text(f"进度: {current}/{total}")

    success, total = data_manager.sync_all_klines(progress_callback=update_progress)
    if success > 0:
        # Clear cache to force reload fresh data
        if 'sqlite_fetcher' in st.session_state:
            st.session_state['sqlite_fetcher'].cache = {}
        st.sidebar.success(f"同步完成: {success}/{total}")
        st.rerun()
    else:
        st.sidebar.error("同步失败")

if st.sidebar.button("🛠️ 修复当日异常数据"):
    with st.spinner("正在清理并修复当日 0 值数据..."):
        # 1. 强制刷新行情以获取 market_base_date
        success, _ = data_manager.sync_stock_list()
        target_date = data_manager.market_base_date
        
        # 兜底逻辑：如果 sync_stock_list 没拿到日期，尝试从数据库现有记录中推断
        if not target_date:
            stocks = db.get_all_stocks()
            dates = [s.last_update_date for s in stocks if s.last_update_date]
            if dates:
                target_date = max(set(dates), key=dates.count)
        
        # 最终兜底：如果还是拿不到，直接用系统当前日期（满足绝大多数修复场景）
        if not target_date:
            target_date = datetime.now().strftime('%Y-%m-%d')
            st.sidebar.warning(f"⚠️ 未能从 API 获取日期，将尝试修复本地今日数据 ({target_date})")
        
        if target_date:
            # 2. 清理数据库中的 0 值记录
            cleared_count = db.clear_invalid_today_data(target_date)
            st.sidebar.info(f"已清理 {cleared_count} 条异常记录 ({target_date})")
            
            # 3. 重新同步
            progress_bar = st.sidebar.progress(0)
            status_text = st.sidebar.empty()
            def update_progress_fix(current, total):
                progress_bar.progress(current / total)
                status_text.text(f"修复进度: {current}/{total}")
                
            # 注意：sync_all_klines 内部会再次调用 sync_stock_list，确保数据最新
            success, total = data_manager.sync_all_klines(progress_callback=update_progress_fix)
            if 'sqlite_fetcher' in st.session_state:
                st.session_state['sqlite_fetcher'].cache = {}
            st.sidebar.success(f"修复完成！")
            st.rerun()
        else:
            st.sidebar.warning("无法识别市场日期。请检查网络连接或 API 服务。")

# Strategy selection
st.sidebar.divider()
st.sidebar.header("选股策略")

# Timeframe Selection
timeframe = st.sidebar.selectbox(
    "K线周期",
    ["日线", "周线", "月线"],
    index=1,
    help="选择策略运行的 K 线周期 (日/周/月)"
)

# Map UI selection to internal timeframe string
timeframe_map = {
    "日线": "daily",
    "周线": "weekly",
    "月线": "monthly"
}
selected_tf = timeframe_map[timeframe]

selected_strategies = st.sidebar.multiselect(
    "选择要运行的策略",
    ["高价股策略", "价格涨幅策略", "沪市二连板策略", "下跌抄底三步法", "多指标共振策略", "主力运作全景图", "EXPMA 趋势启动"],
    default=["EXPMA 趋势启动"]
)

# Engine setup
engine = StockScreeningEngine(fetcher)

if "高价股策略" in selected_strategies:
    threshold = st.sidebar.slider("价格阈值", 0, 2000, 100)
    engine.register_strategy(HighPriceStrategy(fetcher, threshold_price=threshold))

if "价格涨幅策略" in selected_strategies:
    min_change = st.sidebar.slider("最低涨幅 (%)", -10.0, 10.0, 2.0)
    engine.register_strategy(PriceChangeStrategy(fetcher, min_change_pct=min_change))

if "沪市二连板策略" in selected_strategies:
    # Note: ConsecutiveLimitUp is strictly daily logic, but we pass the tf anyway
    engine.register_strategy(ConsecutiveLimitUpStrategy(fetcher))

if "下跌抄底三步法" in selected_strategies:
    engine.register_strategy(BottomFishingStrategy(fetcher, timeframe=selected_tf)) # Updated constructor if applicable

if "多指标共振策略" in selected_strategies:
    engine.register_strategy(MultiIndicatorStrategy(fetcher, timeframe=selected_tf))

if "主力运作全景图" in selected_strategies:
    engine.register_strategy(MainForceCycleStrategy(fetcher, timeframe=selected_tf))

if "EXPMA 趋势启动" in selected_strategies:
    engine.register_strategy(MAConvergenceBreakoutStrategy(fetcher, timeframe=selected_tf))

if st.sidebar.button("开始选股", type="primary", width="stretch"):
    # Create progress container in the main area (sidebar is too narrow for text)
    progress_container = st.empty()
    progress_bar = progress_container.progress(0)
    status_text = st.empty()
    
    def on_progress(current, total, msg):
        progress_bar.progress(current / total)
        status_text.text(msg)
        
    with st.spinner("正在初始化选股引擎..."):
        try:
            results = engine.run_all(progress_callback=on_progress)
            st.session_state['screening_results'] = results
            # Clear current project name when new screening starts
            if 'current_project_name' in st.session_state:
                del st.session_state['current_project_name']
            
            # Clear progress UI
            progress_container.empty()
            status_text.empty()
            st.success("选股完成！")
        except Exception as e:
            st.error(f"选股过程中发生错误: {str(e)}")
            import traceback
            st.error(traceback.format_exc())

# Historical Screening Projects
st.sidebar.divider()
st.sidebar.subheader("📜 历史选股记录")

history_list = db.get_screening_history_list()
if history_list:
    current_proj = st.session_state.get('current_project_name')
    for item in history_list:
        is_active = current_proj == item['project_name']
        label = f"{item['project_name']} ({item['stock_count']})"
        
        # 布局：左侧名称按钮，右侧删除按钮
        col1, col2 = st.sidebar.columns([0.8, 0.2])
        
        # 使用 primary 类型来表示当前选中的记录
        btn_type = "primary" if is_active else "secondary"
        
        with col1:
            if st.button(label, key=f"hist_{item['id']}", type=btn_type, width="stretch"):
                results_data = json.loads(item['results_json'])
                from core.models import StrategyResult
                reconstructed_results = {}
                for s_name, matches in results_data.items():
                    reconstructed_results[s_name] = [StrategyResult(**m) for m in matches]
                st.session_state['screening_results'] = reconstructed_results
                st.session_state['current_project_name'] = item['project_name']
                st.rerun()
            
        with col2:
            if st.button("🗑️", key=f"del_{item['id']}", help="删除记录"):
                db.delete_screening_history(item['id'])
                if is_active:
                    if 'screening_results' in st.session_state: del st.session_state['screening_results']
                    if 'current_project_name' in st.session_state: del st.session_state['current_project_name']
                st.rerun()
else:
    st.sidebar.info("暂无历史记录。")

# Display Results
if 'screening_results' in st.session_state:
    results = st.session_state['screening_results']
    
    # Check if multiple strategies were used to display an intersection badge
    if len(results) > 1:
        st.info("💡 当前结果为多个选股策略的**交集** (仅展示同时满足所有选股条件的股票)")
    
    # Display current project name if loaded from history
    if 'current_project_name' in st.session_state:
        st.header(f"📅 项目: {st.session_state['current_project_name']}")
    else:
        # Show "Save" button for new screening results
        col1, col2 = st.columns([0.8, 0.2])
        col1.header("🔍 选股结果展示")
        if col2.button("💾 保存本次结果", width="stretch"):
            # Calculate total stock count
            total_count = sum(len(matches) for matches in results.values()) if not results else 0
            if len(results) > 1:
                total_count = len(list(results.values())[0]) if results else 0
            
            # Combine strategy names if multiple
            if len(results) > 1:
                main_strategy = " + ".join(results.keys())
            else:
                main_strategy = list(results.keys())[0] if results else "多策略选股"
                
            # Project name: Strategy + Date
            project_name = f"{main_strategy}_{datetime.now().strftime('%Y%m%d')}"
            
            # Serialize results to JSON
            results_to_save = {}
            for s_name, matches in results.items():
                results_to_save[s_name] = [
                    m.model_dump(mode='json') for m in matches
                ]
            
            db.save_screening_history(
                project_name=project_name,
                strategy_name=main_strategy,
                stock_count=total_count,
                results_json=json.dumps(results_to_save)
            )
            st.success(f"结果已成功保存为: {project_name}")
            st.rerun()

    # 1. Aggregate results for single table display
    all_matches = []
    seen_symbols = set()
    combined_data = []
    
    # We take all symbols from the first strategy (since it's an intersection, any will do)
    if results:
        first_strategy = list(results.keys())[0]
        for m in results[first_strategy]:
            if m.stock_symbol not in seen_symbols:
                all_matches.append(m)
                seen_symbols.add(m.stock_symbol)
                
                # Combine info from all strategies if needed (though reasons might be many)
                reasons = []
                for s_name, s_matches in results.items():
                    for sm in s_matches:
                        if sm.stock_symbol == m.stock_symbol:
                            reasons.append(f"[{s_name}] {sm.reason}")
                            break
                
                row = {
                    "代码": m.stock_symbol,
                    "名称": m.stock_name,
                    "满足策略": " + ".join(results.keys()),
                    "详细理由": " | ".join(reasons)
                }
                # Add extra data from the first match as a base
                row.update(m.extra_data)
                combined_data.append(row)

    options = [f"{m.stock_symbol} - {m.stock_name}" for m in all_matches]
    
    # 2. Render a single dataframe
    if combined_data:
        df_combined = pd.DataFrame(combined_data)
        selected_rows = st.dataframe(
            df_combined, 
            width="stretch",
            on_select="rerun",
            selection_mode="single-row",
            key="df_combined_results"
        )
        
        # Row selection logic with safety check
        selection = selected_rows.get("selection", {}).get("rows", [])
        if selection and selection[0] < len(df_combined):
            row_idx = selection[0]
            selected_symbol = df_combined.iloc[row_idx]["代码"]
            selected_name = df_combined.iloc[row_idx]["名称"]
            target_val = f"{selected_symbol} - {selected_name}"
            
            if target_val in options:
                st.session_state["stock_kline_selector"] = target_val
    else:
        st.warning("没有找到满足所有选股条件的股票。")

    # Global K-line view
    st.divider()
    st.subheader("📊 股票详情 (查看 K 线)")
    
    if all_matches:
        # Ensure the selected value is still valid in the current options
        if "stock_kline_selector" not in st.session_state or st.session_state["stock_kline_selector"] not in options:
            st.session_state["stock_kline_selector"] = options[0]

        selected_option = st.selectbox(
            "选择股票查看 K 线 (支持点击上方表格行自动切换):", 
            options,
            key="stock_kline_selector"
        )
        
        if selected_option:
            symbol = selected_option.split(" - ")[0]
            
            # Use a container to hold the chart and status
            chart_container = st.container()
            
            with chart_container:
                status_placeholder = st.empty()
                source_tag = "📂 [本地SQLite数据]" if data_source == "SQLite数据库 (推荐)" else "🌐 [HTTP实时接口]"
                status_placeholder.info(f"{source_tag} 正在请求 {selected_option} 的 K 线数据...")
                
                try:
                    # Get K-line data based on selected timeframe
                    from datetime import datetime, timedelta
                    end_date = datetime.now()
                    
                    # Determine data range
                    fetch_days = 250 # Default for daily
                    if selected_tf in ['weekly', 'week', '1w']:
                        fetch_days = 1000
                    elif selected_tf in ['monthly', 'month', '1mo']:
                        fetch_days = 3000
                        
                    start_date = end_date - timedelta(days=fetch_days)
                    
                    k_data_daily = fetcher.fetch_k_data(
                        symbol, 
                        start_date.strftime('%Y-%m-%d'), 
                        end_date.strftime('%Y-%m-%d')
                    )
                    
                    # Resample data if needed
                    k_data = k_data_daily
                    if selected_tf != 'daily' and not k_data.empty:
                        import polars as pl
                        # Convert to Polars for easy resampling
                        pdf = pl.from_pandas(k_data.reset_index())
                        
                        rule = "1w" if selected_tf in ['weekly', 'week', '1w'] else "1mo"
                        
                        # Dynamic resampling using Polars (consistent with strategies)
                        q = pdf.sort("date").group_by_dynamic(
                            "date", 
                            every=rule, 
                            closed="left"
                        ).agg([
                            pl.col("open").first(),
                            pl.col("high").max(),
                            pl.col("low").min(),
                            pl.col("close").last(),
                            pl.col("volume").sum(),
                            pl.col("date").last().alias("period_end_date")
                        ]).with_columns(
                            pl.col("period_end_date").alias("date")
                        ).drop("period_end_date").sort("date")
                        
                        # Convert back to Pandas for plotting
                        k_data = q.to_pandas().set_index("date")
                    
                    if not k_data.empty:
                        status_placeholder.success(f"✅ 已成功获取 {selected_option} 的 {len(k_data)} 条 {timeframe} K 线记录")
                        
                        # --- 计算技术指标 ---
                        df = k_data.copy()
                        # 1. MACD (10, 23, 8)
                        exp1 = df['close'].ewm(span=10, adjust=False).mean()
                        exp2 = df['close'].ewm(span=23, adjust=False).mean()
                        df['macd'] = exp1 - exp2
                        df['macd_signal'] = df['macd'].ewm(span=8, adjust=False).mean()
                        df['macd_hist'] = df['macd'] - df['macd_signal']
                        
                        # 2. RSI (6, 12, 24)
                        def calc_rsi(series, period):
                            delta = series.diff()
                            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
                            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
                            rs = gain / loss
                            return 100 - (100 / (1 + rs))
                        
                        df['rsi6'] = calc_rsi(df['close'], 6)
                        df['rsi12'] = calc_rsi(df['close'], 12)
                        df['rsi24'] = calc_rsi(df['close'], 24)
                        
                        # 3. MA (5, 10, 20)
                        df['ma5'] = df['close'].rolling(window=5).mean()
                        df['ma10'] = df['close'].rolling(window=10).mean()
                        df['ma20'] = df['close'].rolling(window=20).mean()

                        # --- 创建多子图 K 线 ---
                        # 行比例: K线(0.5), 成交量(0.15), MACD(0.175), RSI(0.175)
                        fig = make_subplots(
                            rows=4, cols=1, 
                            shared_xaxes=True, 
                            vertical_spacing=0.03,
                            row_heights=[0.5, 0.15, 0.175, 0.175],
                            subplot_titles=("K线图", "成交量 (VOL)", "MACD", "RSI")
                        )

                        # 1. K线图 (Row 1)
                        fig.add_trace(go.Candlestick(
                            x=df.index,
                            open=df['open'], high=df['high'], low=df['low'], close=df['close'],
                            name="K线",
                            increasing_line_color='red', increasing_fillcolor='red',
                            decreasing_line_color='green', decreasing_fillcolor='green'
                        ), row=1, col=1)
                        
                        # 添加 MA 均线
                        fig.add_trace(go.Scatter(x=df.index, y=df['ma5'], name="MA5", line=dict(color='#FFFFFF', width=2.0)), row=1, col=1) # 纯白
                        fig.add_trace(go.Scatter(x=df.index, y=df['ma10'], name="MA10", line=dict(color='#FFFF00', width=2.0)), row=1, col=1) # 亮黄
                        fig.add_trace(go.Scatter(x=df.index, y=df['ma20'], name="MA20", line=dict(color='#FF00FF', width=2.0)), row=1, col=1) # 亮品红

                        # 2. 成交量 (Row 2)
                        colors = ['red' if df['close'].iloc[i] >= df['open'].iloc[i] else 'green' for i in range(len(df))]
                        fig.add_trace(go.Bar(
                            x=df.index, y=df['volume'],
                            name="成交量",
                            marker_color=colors,
                            opacity=0.8,
                            # Prevent overlap by setting bargap manually if needed, 
                            # but Plotly usually handles this well unless dates are messy.
                            # We can force using 'category' type for x-axis if rangebreaks don't work well,
                            # but rangebreaks are preferred.
                            # Setting bargap globally in layout is better.
                        ), row=2, col=1)

                        # 3. MACD (Row 3)
                        fig.add_trace(go.Scatter(x=df.index, y=df['macd'], name="DIFF", line=dict(color='#00d1ff', width=2.0)), row=3, col=1) # 亮青色
                        fig.add_trace(go.Scatter(x=df.index, y=df['macd_signal'], name="DEA", line=dict(color='#ff9900', width=2.0)), row=3, col=1) # 亮橙色
                        # MACD 柱状图
                        hist_colors = ['red' if val >= 0 else 'green' for val in df['macd_hist']]
                        fig.add_trace(go.Bar(x=df.index, y=df['macd_hist'], name="MACD柱", marker_color=hist_colors, opacity=0.7), row=3, col=1)

                        # 4. RSI (Row 4)
                        fig.add_trace(go.Scatter(x=df.index, y=df['rsi6'], name="RSI6", line=dict(color='#FFFFFF', width=2.0)), row=4, col=1) # 白色
                        fig.add_trace(go.Scatter(x=df.index, y=df['rsi12'], name="RSI12", line=dict(color='#FFFF00', width=2.0)), row=4, col=1) # 黄色
                        fig.add_trace(go.Scatter(x=df.index, y=df['rsi24'], name="RSI24", line=dict(color='#00FF00', width=2.0)), row=4, col=1) # 绿色
                        # RSI 参考线
                        fig.add_hline(y=70, line_dash="dash", line_color="#808080", line_width=1, row=4, col=1) # 灰色
                        fig.add_hline(y=30, line_dash="dash", line_color="#808080", line_width=1, row=4, col=1)

                        fig.update_layout(
                            title=f"{selected_option} 历史 K 线及技术指标",
                            xaxis_rangeslider_visible=False,
                            height=900, # 增加总高度以容纳子图
                            template="plotly_dark",
                            # 显式设置背景色为深色，防止“纯白”背景干扰
                            plot_bgcolor='#0E1117',
                            paper_bgcolor='#0E1117',
                            margin=dict(l=10, r=10, t=50, b=10),
                            showlegend=False,
                            bargap=0.2, # Fix overlapping bars
                            # 进一步调暗网格线
                            xaxis=dict(gridcolor='#262730', zerolinecolor='#262730'),
                            yaxis=dict(gridcolor='#262730', zerolinecolor='#262730'),
                            xaxis2=dict(gridcolor='#262730', zerolinecolor='#262730'),
                            yaxis2=dict(gridcolor='#262730', zerolinecolor='#262730'),
                            xaxis3=dict(gridcolor='#262730', zerolinecolor='#262730'),
                            yaxis3=dict(gridcolor='#262730', zerolinecolor='#262730'),
                            xaxis4=dict(gridcolor='#262730', zerolinecolor='#262730'),
                            yaxis4=dict(gridcolor='#262730', zerolinecolor='#262730'),
                        )
                        
                        # Remove non-trading days (weekends and holidays)
                        # NOTE: For weekly/monthly data, rangebreaks might cause issues if not aligned perfectly.
                        # For daily, it works great. For weekly/monthly, we might just want to use category axis 
                        # OR ensure rangebreaks are only applied for daily.
                        if selected_tf == 'daily':
                            all_days = pd.date_range(start=df.index.min(), end=df.index.max())
                            holidays = all_days.difference(df.index)
                            fig.update_xaxes(rangebreaks=[dict(values=holidays)])
                        else:
                            # For weekly/monthly, use category axis to avoid wide gaps/bars
                            # This treats each bar as a discrete category, packing them tightly
                            fig.update_xaxes(type='category')
                        
                        # --- ADD DRAWING FOR BOTTOM FISHING STRATEGY ---
                        # IMPORTANT: Ensure the dates from strategy results match the K-line chart dates.
                        # Strategy results might be computed on a different timeframe or date alignment.
                        # For visualization, we should try to map strategy dates to the nearest available date in df.
                        
                        def find_nearest_date(target_date_str, index):
                            try:
                                target = pd.to_datetime(target_date_str)
                                # Find nearest index
                                nearest_idx = index.get_indexer([target], method='nearest')[0]
                                return index[nearest_idx]
                            except:
                                return target_date_str

                        for strategy_name, matches in results.items():
                            if strategy_name == "下跌抄底三步法":
                                for match in matches:
                                    if match.stock_symbol == symbol:
                                        ed = match.extra_data
                                        # Map dates to chart timeframe
                                        h1_date = find_nearest_date(ed.get("h1_date"), df.index)
                                        h2_date = find_nearest_date(ed.get("h2_date"), df.index)
                                        signal_date = find_nearest_date(ed.get("signal_date"), df.index)
                                        
                                        h1_price = ed.get("h1_price")
                                        h2_price = ed.get("h2_price")
                                        signal_price = ed.get("signal_price")
                                        support_price = ed.get("support_price")
                                        
                                        # 1. Draw Support Line (Horizontal) - 在 Row 1
                                        first_date_str = df.index[0] # Use index object directly for Plotly
                                        last_date_str = df.index[-1]
                                        fig.add_shape(type="line",
                                            x0=first_date_str, y0=support_price,
                                            x1=last_date_str, y1=support_price,
                                            line=dict(color="LightSeaGreen", width=2, dash="dash"),
                                            row=1, col=1
                                        )
                                        
                                        # 2. Draw Pressure Trend Line - 在 Row 1
                                        fig.add_shape(type="line",
                                            x0=h1_date, y0=h1_price,
                                            x1=last_date_str, y1=ed.get("current_trendline_price"),
                                            line=dict(color="Red", width=2),
                                            row=1, col=1
                                        )
                                        
                                        # 3. Mark H1, H2, and Signal Point - 在 Row 1
                                        fig.add_trace(go.Scatter(
                                            x=[h1_date, h2_date, signal_date],
                                            y=[h1_price, h2_price, signal_price],
                                            mode='markers+text',
                                            marker=dict(size=10, color=['red', 'red', 'gold']),
                                            text=['H1', 'H2', '买入信号'],
                                            textposition=['top center', 'top center', 'bottom center'],
                                            showlegend=False
                                        ), row=1, col=1)
                                        break
                            
                            elif strategy_name == "主力运作全景图":
                                for match in matches:
                                    if match.stock_symbol == symbol:
                                        ed = match.extra_data
                                        # Map dates to chart timeframe
                                        b_start = find_nearest_date(ed.get("building_start"), df.index)
                                        b_end = find_nearest_date(ed.get("building_end"), df.index)
                                        s_start = find_nearest_date(ed.get("shaking_start"), df.index)
                                        s_end = find_nearest_date(ed.get("shaking_end"), df.index)
                                        breakout_date = find_nearest_date(ed.get("breakout_date"), df.index)
                                        
                                        # 1. 绘制建仓期 (蓝色)
                                        fig.add_vrect(
                                            x0=b_start, x1=b_end,
                                            fillcolor="rgba(0, 0, 255, 0.1)",
                                            layer="below", line_width=0,
                                            annotation_text="建仓期 (横盘)",
                                            annotation_position="top left",
                                            row=1, col=1
                                        )
                                        
                                        # 2. 绘制洗盘期 (黄色)
                                        fig.add_vrect(
                                            x0=s_start, x1=s_end,
                                            fillcolor="rgba(255, 255, 0, 0.1)",
                                            layer="below", line_width=0,
                                            annotation_text="洗盘期 (打压)",
                                            annotation_position="bottom left", # Move to bottom to avoid overlap
                                            row=1, col=1
                                        )
                                        
                                        # 3. 标记突破点
                                        last_date_str = df.index[-1]
                                        fig.add_vrect(
                                            x0=breakout_date, x1=last_date_str,
                                            fillcolor="rgba(255, 0, 0, 0.15)",
                                            layer="below", line_width=0,
                                            annotation_text="拉升启动",
                                            annotation_position="top right", # Move to right
                                            row=1, col=1
                                        )
                                        
                                        # 在突破点画一个小箭头或标记
                                        fig.add_annotation(
                                            x=breakout_date, y=df.loc[breakout_date, 'low'],
                                            text="🚀 买入点",
                                            showarrow=True, arrowhead=2,
                                            ax=0, ay=40,
                                            bgcolor="gold", font=dict(color="black"),
                                            row=1, col=1
                                        )
                                        break
                        
                        # Use a unique key based on symbol to force redraw
                        st.plotly_chart(fig, width="stretch", key=f"plotly_chart_{symbol}")
                    else:
                        status_placeholder.error(f"❌ 无法获取 {symbol} 的 K 线数据。")
                        st.warning("请检查：\n1. API 服务是否正常运行\n2. 该股票在请求的时间范围内是否有交易\n3. 终端日志中的具体错误信息")
                except Exception as e:
                    status_placeholder.error(f"💥 加载 K 线图时发生崩溃")
                    st.exception(e)
    
else:
    st.info("请在左侧边栏选择策略并点击“开始选股”按钮。")
