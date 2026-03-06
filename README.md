# 📈 A股量化选股工具 (Stock Strategy Tool)

![Version](https://img.shields.io/badge/version-v0.2-blue) ![Python](https://img.shields.io/badge/python-3.9%2B-green) ![Streamlit](https://img.shields.io/badge/streamlit-1.30%2B-red) ![Polars](https://img.shields.io/badge/polars-fast-orange)

这是一个基于 Python 开发的高性能 A 股选股与分析工具，专为个人投资者设计。它集成了多种经典的实战策略，利用 Polars 高性能引擎实现秒级全市场筛选，并通过 Streamlit 提供交互式的数据可视化分析。

## ✨ 核心特性 (Key Features)

### 1. 🔄 全周期支持 (Multi-Timeframe Analysis)
系统支持在不同时间级别上进行选股和分析，满足长中短线需求：
- **日线 (Daily)**: 适合短线捕捉强势股和连板妖股。
- **周线 (Weekly)**: 适合中线波段，过滤短期噪音，捕捉主升浪。
- **月线 (Monthly)**: 适合长线价值投资和底部反转识别。
*注：系统会自动将基础日线数据聚合（Resample）为周/月线数据，无需额外下载数据。*

### 2. 🚀 极致性能 (High Performance)
- **Polars 引擎**: 核心策略计算基于 **Polars (Rust内核)**，在普通 PC 上即可实现 5000+ 股票的毫秒级筛选。
- **智能缓存 (Smart Cache)**: 
  - 实现**惰性加载**与**持久化缓存**，首次查询后数据驻留内存。
  - 自动识别周期切换，仅在数据范围不足时触发增量预取。
- **进度追踪**: 实时可视化的选股进度条，让计算过程不再黑盒。

### 3. 📊 专业可视化 (Advanced Visualization)
- **交互式 K 线图**: 基于 Plotly 的高性能图表，支持缩放、平移。
- **自适应坐标轴**: 针对周线/月线优化 X 轴显示，消除非交易日空白，解决柱状图重叠问题。
- **智能标注**: 
  - 自动在图表上标记 **建仓区 (蓝)**、**洗盘区 (黄)**、**拉升区 (红)**。
  - 精准绘制 **趋势线**、**支撑线** 和 **🚀 买入信号点**。
  - 严格的时序逻辑，确保标注文字和区域清晰不重叠。

---

## 🧠 精选策略库 (Strategies)

### 🐂 趋势类
- **主力运作全景图 (Main Force Cycle)**:
  - 深度识别主力资金的 **建仓 -> 洗盘 -> 拉升** 三阶段运作痕迹。
  - 结合波动率收敛与均线系统，精准定位洗盘结束后的起爆点。
  - *v0.2 更新：支持周线/月线级别的形态识别，参数自适应调整。*

- **EXPMA 趋势启动**:
  - 基于 EXPMA(12, 50) 指标判断中期多头趋势。
  - 结合均线粘合与放量突破，捕捉趋势加速点。

### 🐻 抄底类
- **下跌抄底三步法 (Bottom Fishing)**:
  - 自动识别长期下跌趋势中的 **压力趋势线** 和 **底部支撑位**。
  - 寻找放量突破压力线的反转信号，适合左侧交易者。

### ⚡ 短线类
- **多指标共振**: MACD + RSI + KDJ 多周期金叉共振。
- **沪市二连板**: 捕捉连板强势股（仅限日线）。
- **高价/低价策略**: 基础的价格筛选。

---

## 🛠️ 快速开始 (Quick Start)

### 1. 环境准备
确保已安装 Python 3.9+，然后安装依赖：
```bash
pip install -r requirements.txt
```

### 2. 启动应用
```bash
streamlit run src/main.py
```

### 3. 数据准备
1. 在侧边栏选择数据源（推荐 **SQLite数据库**）。
2. 配置 API 地址（默认为 `http://127.0.0.1:8080`）。
   - **注意**: 本系统依赖 **[TDX-API](https://github.com/rainx/TDX-API)** (或其他兼容的通达信 HTTP 接口) 来获取实时和历史行情数据，请确保该服务已在目标地址运行。
3. 首次使用请点击 **“数据同步管理” -> “同步全 market K 线”**。

---

## 📂 项目架构

```
Stock_Strategy_Tool/
├── src/
│   ├── core/               # 核心引擎
│   │   ├── engine.py       # 策略调度与执行
│   │   ├── data_fetcher.py # 数据获取与缓存 (SQLite/HTTP)
│   │   └── database.py     # 数据库操作
│   ├── strategies/         # 策略实现 (Polars)
│   │   ├── base_strategy.py # 策略基类 (含 Resample 逻辑)
│   │   └── example_strategy.py # 具体策略代码
│   └── main.py             # Streamlit 入口与 UI 逻辑
├── data/                   # SQLite 数据库文件 (自动生成)
└── requirements.txt        # 依赖列表
```

## 📝 版本历史

### v0.2 (Current)
- ✨ **新增**: 全面支持 日/周/月 多周期选股。
- 🎨 **优化**: K 线图可视化重构，修复周线柱状图重叠，优化标注位置。
- ⚡ **性能**: 引入 Session 级缓存和进度条，大幅提升交互体验。
- 🐛 **修复**: 修正了 Pandas `FutureWarning` 及数据预取逻辑。

### v0.1
- 初始版本，基于 Polars 的日线选股引擎。
- 包含基础的主力运作与多指标策略。

---
*Disclaimer: 本工具仅供技术交流与学习，不构成任何投资建议。股市有风险，入市需谨慎。*
