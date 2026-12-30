# Cross-Market Daily Quant Research Framework (CN + HK + US)

面向 **A股 + 港股 + 美股** 的日线级量化研究与回测框架，实现 **50% 核心全球 ETF 动量轮动 + 50% 卫星龙头波段交易**，严格控制总持仓 **≤ 10 只**，并内置多币种汇率换算、多市场交易日历对齐、无未来函数（T 日收盘信号 → T+1 日开盘成交）与真实市场微观规则。

## 目录结构

```text
quant_cross_market/
├── config/
│   ├── universe.yaml               # 跨市场核心 ETF 池(10只) + 卫星龙头/行业ETF池(44只) + 基准与防御资产
│   ├── universe_crisis_alpha.yaml  # 抗滞胀增强核心池(13只，新增 DBMF/KMLM/DBC 危机 Alpha)
│   └── strategy.yaml               # 策略参数、风控阈值、三地佣金/印花税/滑点/涨跌停规则
├── src/quant_cm/
│   ├── config.py               # 配置加载器
│   ├── data/
│   │   ├── schema.py           # 统一 OHLCV/FX 数据格式与质量校验
│   │   ├── store.py            # 本地 Parquet 数据仓库 + 日历/汇率对齐（单标的单源保护）
│   │   └── providers/
│   │       ├── tushare_provider.py   # A股日线、场内ETF、复权因子、汇率(fx_daily)、基本面筛选
│   │       ├── akshare_provider.py   # 港美股日线与复权因子（云端/本地免限流）
│   │       ├── yfinance_provider.py  # Yahoo v8 Chart 港美股日线与汇率（本地电脑直连推荐）
│   │       ├── futu_provider.py      # 富途 OpenD 适配器（可选）
│   │       └── synthetic_provider.py # 离线合成数据生成器（单元测试用）
│   ├── strategies/
│   │   ├── indicators.py       # 严格按原生交易日计算的均线/ATR/RSI/斜率×R²/相对强弱
│   │   ├── core_rotation.py    # 50% 核心全球多资产 ETF 动量轮动（MA60过滤 + 波动率倒数配权）
│   │   └── satellite_swing.py  # 50% 卫星波段（支持回调/突破/混合 + ATR硬止损/保本/移动止盈/时间止损）
│   └── engine/
│       ├── market_rules.py     # A股T+1/涨跌停/100股手数、港股每手与双边印花税、美股规则
│       ├── backtester.py       # 多币种跨市场日线事件驱动回测引擎（确定性排序，支持统一池/双账户分池）
│       ├── metrics.py          # 收益、夏普、回撤、胜率、盈亏比、换手率与市场敞口统计
│       ├── dashboard.py        # 独立交互式前端看板 HTML + 结构化 JSON 导出
│       └── report.py           # Plotly 交互式 HTML 对比报告生成
├── scripts/
│   ├── sync_data.py            # 拉取并增量同步数据到本地 Parquet 仓
│   ├── run_backtest.py         # 一键对比 5 套策略方案并生成交互式看板
│   ├── run_ab_crisis_alpha.py  # 原核心池 vs 危机 Alpha 增强核心池 A/B 对照回测
│   └── daily_signal.py         # 生成下一交易日 08:30 调仓建议清单
└── tests/
    └── test_engine.py          # 单元测试（零未来函数、手数、费用、持仓上限、确定性回归）
```

## 快速开始

```bash
# 1. 激活虚拟环境并安装本地包
source .venv/bin/activate
pip install -e .

# 2. 同步历史日线数据到本地 Parquet（配置 TUSHARE_TOKEN 后 A 股与汇率自动走 Tushare Pro）
export TUSHARE_TOKEN="你的tushare_token"
python scripts/sync_data.py --hk-us-source akshare --start 2019-06-01
# 若需同步抗滞胀增强池 (含 DBMF/KMLM/DBC):
# python scripts/sync_data.py --universe config/universe_crisis_alpha.yaml --hk-us-source akshare --start 2019-06-01

# 3. 运行多方案回测对比并生成交互式看板
python scripts/run_backtest.py

# 4. 运行危机 Alpha 增强核心池 A/B 对照实验
python scripts/run_ab_crisis_alpha.py

# 5. 查看最新模拟持仓与下一交易日调仓清单
python scripts/daily_signal.py --universe config/universe_crisis_alpha.yaml
```
