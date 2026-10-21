"""MCP servers for market data and paper-trading accounts (the 'Autonomous Traders' pattern).

    python -m fin_research.mcp_market      # stdio server usable from Claude Desktop / Claude Code
"""
from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .market import Market, SampleMarket, snapshot
from .portfolio import Accounts, RiskViolation
from .screener import ScreenCriteria, screen


def create_market_server(market: Market) -> MCPServer:
    mcp = MCPServer("market", instructions="Market data. Prices are end-of-day.")

    @mcp.tool()
    def screen_stocks(sectors: list[str] | None = None, max_pe: float | None = None,
                      min_revenue_growth: float | None = None, min_dividend_yield: float | None = None,
                      uptrend_only: bool = False, top: int = 8) -> list[dict[str, Any]]:
        """Screen the universe with optional filters; results ranked by a multi-factor score."""
        c = ScreenCriteria(sectors=sectors or [], max_pe=max_pe, min_revenue_growth=min_revenue_growth,
                           min_dividend_yield=min_dividend_yield, uptrend_only=uptrend_only)
        keys = ["ticker", "name", "sector", "price", "pe", "revenue_growth", "profit_margin", "dividend_yield",
                "return_6m", "volatility", "trend", "rsi14", "score"]
        return [{k: s[k] for k in keys} for s in screen(market, c, top)]

    @mcp.tool()
    def get_snapshot(ticker: str) -> dict[str, Any]:
        """Fundamentals + technicals (returns, volatility, Sharpe, drawdown, SMA50/200, RSI) for one ticker."""
        try:
            return snapshot(market, ticker)
        except ValueError as e:
            raise ToolError(str(e)) from e

    @mcp.tool()
    def get_news(ticker: str) -> list[dict[str, str]]:
        """Recent headlines for a ticker."""
        try:
            return market.news(ticker)
        except ValueError as e:
            raise ToolError(str(e)) from e

    return mcp


def create_accounts_server(accounts: Accounts) -> MCPServer:
    mcp = MCPServer("accounts", instructions="Paper-trading accounts. Long only; risk limits are enforced server-side.")

    @mcp.tool()
    def get_portfolio(account: str) -> dict[str, Any]:
        """Cash, equity and positions (weight, P&L) for an account."""
        try:
            return accounts.report(account)
        except ValueError as e:
            raise ToolError(str(e)) from e

    @mcp.tool()
    def buy(account: str, ticker: str, quantity: int, rationale: str) -> dict[str, Any]:
        """Buy shares at the current price. Requires a rationale; risk limits apply."""
        try:
            return accounts.trade(account, ticker, "buy", quantity, rationale)
        except (RiskViolation, ValueError) as e:
            raise ToolError(f"rejected: {e}") from e

    @mcp.tool()
    def sell(account: str, ticker: str, quantity: int, rationale: str) -> dict[str, Any]:
        """Sell shares at the current price. Requires a rationale."""
        try:
            return accounts.trade(account, ticker, "sell", quantity, rationale)
        except (RiskViolation, ValueError) as e:
            raise ToolError(f"rejected: {e}") from e

    @mcp.tool()
    def risk_limits() -> dict[str, Any]:
        """The hard risk limits enforced on every trade."""
        return accounts.limits.__dict__

    return mcp


if __name__ == "__main__":
    import sys

    m = SampleMarket()
    which = sys.argv[1] if len(sys.argv) > 1 else "market"
    (create_market_server(m) if which == "market" else create_accounts_server(Accounts(m, "accounts.sqlite3"))).run("stdio")
