"""Reference apps the offline policy 'writes' (so the full build/test/debug loop runs without an API).

Each template's first engineering draft contains a realistic bug that the QA tests catch
and the debugger fixes - demonstrating the self-correcting loop deterministically.
"""

ACCOUNTS = {
    "keywords": ["account", "trading", "portfolio", "deposit", "withdraw"],
    "title": "Trading account management",
    "stories": [
        "As a user I can create an account and deposit or withdraw funds",
        "As a user I can buy and sell shares at the current price",
        "As a user I can see my holdings, portfolio value and profit or loss",
        "As a user I can list my transactions",
    ],
    "criteria": [
        "Withdrawals that would make the balance negative are rejected",
        "Buying more than the cash balance allows is rejected",
        "Selling more shares than held is rejected",
        "Profit/loss is portfolio value plus cash minus net deposits",
    ],
    "modules": {
        "accounts/pricing.py": "Share price lookup (get_share_price) with fixed test prices",
        "accounts/account.py": "Account class: deposit, withdraw, buy, sell, holdings, value, profit/loss, transactions",
    },
    "files": {
        "accounts/__init__.py": "from .account import Account, InsufficientFunds\nfrom .pricing import get_share_price\n",
        "accounts/pricing.py": '''"""Share prices (fixed values for testing; swap for a market data API)."""

PRICES = {"AAPL": 190.0, "TSLA": 250.0, "GOOGL": 140.0}


def get_share_price(symbol: str) -> float:
    try:
        return PRICES[symbol.upper()]
    except KeyError:
        raise ValueError(f"unknown symbol {symbol}") from None
''',
        "accounts/account.py": '''"""A simple trading account."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from .pricing import get_share_price


class InsufficientFunds(ValueError):
    pass


@dataclass
class Transaction:
    kind: str
    amount: float
    symbol: str = ""
    quantity: int = 0
    at: datetime = field(default_factory=datetime.now)


class Account:
    def __init__(self, owner: str, price_fn=get_share_price) -> None:
        self.owner = owner
        self.cash = 0.0
        self.net_deposits = 0.0
        self.holdings: dict[str, int] = {}
        self.transactions: list[Transaction] = []
        self._price = price_fn

    def deposit(self, amount: float) -> None:
        if amount <= 0:
            raise ValueError("deposit must be positive")
        self.cash += amount
        self.net_deposits += amount
        self.transactions.append(Transaction("deposit", amount))

    def withdraw(self, amount: float) -> None:
        if amount <= 0:
            raise ValueError("withdrawal must be positive")
        # BUG-MARKER
        self.cash -= amount
        self.net_deposits -= amount
        self.transactions.append(Transaction("withdraw", amount))

    def buy(self, symbol: str, quantity: int) -> None:
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        cost = self._price(symbol) * quantity
        if cost > self.cash:
            raise InsufficientFunds(f"need {cost:.2f}, have {self.cash:.2f}")
        self.cash -= cost
        self.holdings[symbol] = self.holdings.get(symbol, 0) + quantity
        self.transactions.append(Transaction("buy", cost, symbol, quantity))

    def sell(self, symbol: str, quantity: int) -> None:
        if quantity <= 0 or self.holdings.get(symbol, 0) < quantity:
            raise ValueError(f"cannot sell {quantity} {symbol}")
        proceeds = self._price(symbol) * quantity
        self.cash += proceeds
        self.holdings[symbol] -= quantity
        if not self.holdings[symbol]:
            del self.holdings[symbol]
        self.transactions.append(Transaction("sell", proceeds, symbol, quantity))

    def portfolio_value(self) -> float:
        return sum(self._price(s) * q for s, q in self.holdings.items())

    def profit_loss(self) -> float:
        return round(self.portfolio_value() + self.cash - self.net_deposits, 2)
''',
    },
    "bug": ("        # BUG-MARKER\n",
            "        if amount > self.cash:\n            raise InsufficientFunds(f\"cannot withdraw {amount:.2f}; balance is {self.cash:.2f}\")\n"),
    "tests": {
        "tests/test_account.py": '''import pytest

from accounts import Account, InsufficientFunds, get_share_price


def make():
    a = Account("ada")
    a.deposit(1000)
    return a


def test_deposit_and_withdraw():
    a = make()
    a.withdraw(400)
    assert a.cash == 600


def test_cannot_overdraw():
    a = make()
    with pytest.raises(InsufficientFunds):
        a.withdraw(1500)
    assert a.cash == 1000


def test_buy_sell_and_pnl():
    a = make()
    a.buy("AAPL", 2)
    assert a.holdings == {"AAPL": 2} and a.cash == 1000 - 2 * get_share_price("AAPL")
    assert a.profit_loss() == 0
    a.sell("AAPL", 1)
    assert a.holdings == {"AAPL": 1}


def test_limits():
    a = make()
    with pytest.raises(InsufficientFunds):
        a.buy("TSLA", 10)
    with pytest.raises(ValueError):
        a.sell("GOOGL", 1)
    assert [t.kind for t in a.transactions] == ["deposit"]
''',
    },
}

TODO = {
    "keywords": ["todo", "task list", "to-do", "tasks"],
    "title": "Task tracker",
    "stories": ["As a user I can add tasks with a priority and optional due date",
                "As a user I can complete tasks and list open tasks by priority",
                "As a user I can see overdue tasks"],
    "criteria": ["Completing an unknown task id raises KeyError", "Open tasks are sorted high > medium > low",
                 "Overdue = open tasks with a due date before today"],
    "modules": {"todo/tasks.py": "TaskList with add, complete, open_tasks, overdue"},
    "files": {
        "todo/__init__.py": "from .tasks import Task, TaskList\n",
        "todo/tasks.py": '''"""A small task tracker."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

PRIORITY = {"high": 0, "medium": 1, "low": 2}


@dataclass
class Task:
    id: int
    title: str
    priority: str = "medium"
    due: date | None = None
    done: bool = False


class TaskList:
    def __init__(self) -> None:
        self._tasks: dict[int, Task] = {}
        self._next = 1

    def add(self, title: str, priority: str = "medium", due: date | None = None) -> Task:
        if priority not in PRIORITY:
            raise ValueError(f"priority must be one of {list(PRIORITY)}")
        t = Task(self._next, title, priority, due)
        self._tasks[t.id] = t
        self._next += 1
        return t

    def complete(self, task_id: int) -> Task:
        # BUG-MARKER
        t = self._tasks.get(task_id) or Task(task_id, "?")
        t.done = True
        return t

    def open_tasks(self) -> list[Task]:
        return sorted((t for t in self._tasks.values() if not t.done), key=lambda t: (PRIORITY[t.priority], t.id))

    def overdue(self, today: date | None = None) -> list[Task]:
        today = today or date.today()
        return [t for t in self.open_tasks() if t.due and t.due < today]
''',
    },
    "bug": ("        # BUG-MARKER\n        t = self._tasks.get(task_id) or Task(task_id, \"?\")\n",
            "        t = self._tasks[task_id]\n"),
    "tests": {
        "tests/test_tasks.py": '''from datetime import date

import pytest

from todo import TaskList


def test_priority_order_and_overdue():
    tl = TaskList()
    tl.add("low thing", "low")
    tl.add("urgent", "high", due=date(2020, 1, 1))
    tl.add("normal")
    assert [t.title for t in tl.open_tasks()] == ["urgent", "normal", "low thing"]
    assert [t.title for t in tl.overdue(date(2026, 1, 1))] == ["urgent"]


def test_complete():
    tl = TaskList()
    t = tl.add("x")
    tl.complete(t.id)
    assert tl.open_tasks() == []
    with pytest.raises(KeyError):
        tl.complete(999)
''',
    },
}

TEMPLATES = [ACCOUNTS, TODO]


def pick(requirements: str) -> dict:
    low = requirements.lower()
    return max(TEMPLATES, key=lambda t: sum(k in low for k in t["keywords"]))
