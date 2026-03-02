# A股选股工具 (Stock Selection Tool)

这是一个基于 Python 开发的 A 股选股工具，支持自定义策略和图形化界面展示。

## 项目架构

- `src/core`: 核心逻辑，包括数据获取引擎和选股引擎。
- `src/strategies`: 策略库，用户可以在此定义不同的选股策略。
- `src/utils`: 通用工具类。
- `src/main.py`: Streamlit 图形化界面入口。
- `config/`: 配置文件目录。

## 功能特点

- **多策略支持**: 插件化策略设计，易于扩展。
- **A股全市场遍历**: 支持沪深两市股票遍历选股。
- **自定义数据源**: 通过 HTTP 接口获取实时/历史行情数据。
- **可视化展示**: 使用 Streamlit 提供直观的策略筛选结果展示。

## 快速开始

1. 安装依赖:
   ```bash
   pip install -r requirements.txt
   ```

2. 启动应用:
   ```bash
   streamlit run src/main.py
   ```

3. 在界面左侧配置您的 API 地址，默认为 `http://127.0.0.1:8080`。

## 开发者说明

### 已对接的 HTTP 接口 (TDX-API)
本项目已根据 `F:\DockerAPP\tdx-api` 下的文档对接了以下接口：
- `GET /api/codes`: 获取全市场股票列表。
- `POST /api/batch-quote`: 批量获取实时行情（50只/次）。
- `GET /api/kline-history`: 获取历史日 K 线数据。

**数据单位处理**:
- 价格：自动将 API 的“厘”转换为“元”。
- 成交量：保留“手”作为单位。
- 时间：自动处理 ISO 时间格式并转换为 Pandas Datetime。

### 如何添加新策略
1. 在 `src/strategies/` 目录下创建一个继承自 `BaseStrategy` 的 Python 类。
2. 实现 `screen` 方法，该方法接收 `List[StockInfo]` 并返回 `List[StrategyResult]`。
3. 在 `src/main.py` 中注册您的新策略。

### 数据库部署建议
如果您需要持久化选股结果或缓存行情数据，我建议部署 **PostgreSQL**。我可以为您编写数据库访问层代码（使用 SQLAlchemy 或 Tortoise ORM），以便您可以方便地存储和查询选出的股票。
