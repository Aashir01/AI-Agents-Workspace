# 04 · Financial & Investment Research Assistant

Stock screening, news summaries, a stock-picker crew, autonomous paper-trading agents and portfolio alerts.

**Builds on:** Stock Picker crew (wk 3) · Autonomous Traders (wk 6, MCP market + accounts servers)

> Research tooling only — **not investment advice**. The default market is a deterministic *sample market of
> fictional companies*; install `yfinance` and use `YFinanceMarket` for real data.

## Components

| Module | What it does |
|---|---|
| `market.py` | `Market` interface; `SampleMarket` (seeded, offline) and `YFinanceMarket`; analytics: returns, volatility, Sharpe, max drawdown, SMA50/200, RSI |
| `screener.py` | Composable filters (sector, P/E, growth, yield, leverage, trend, volatility, penny-stock floor) + multi-factor score |
| `agents.py` | `news_digest` (structured sentiment) · `StockPickerCrew` (trend scout → analyst → picker, memory of past picks) · `Trader` personas (value / growth-momentum / income) |
| `mcp_market.py` | MCP servers: **market** (screen, snapshot, news) and **accounts** (portfolio, buy, sell, risk limits) |
| `portfolio.py` | SQLite paper-trading ledger with **hard risk limits** (position %, trade size, cash buffer, no shorting, no penny stocks, daily trade cap, mandatory rationale) and an **alert engine** (price moves, drawdown from cost, concentration, RSI extremes, negative news; deduplicated; console or webhook delivery) |

Safety: risk limits are enforced inside the accounts server (the model can't bypass them), trades above
`approval_over` need a human, outputs pass a compliance guardrail (no "guaranteed returns"), and every response
carries a disclaimer.

## Run

```bash
python -m fin_research screen --sector Technology --uptrend
python -m fin_research news NOVA QBIT
python -m fin_research pick --sector Healthcare
python -m fin_research trade --traders warren cathie ray
python -m fin_research alerts --account cathie --watch QBIT
python -m fin_research.mcp_market market      # serve market data over MCP (stdio)
```
