"""ERP MCP server: products, inventory, sales orders and purchase orders.

Write operations (purchase orders, stock adjustments) are audited and can be
disabled with MCP_ROLE=readonly. Purchase orders above an approval threshold are
created in 'pending_approval' status for a human to release.
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from .common import Guard, connect, rows

PO_APPROVAL_THRESHOLD = 5000.0

SCHEMA = """
CREATE TABLE IF NOT EXISTS products (sku TEXT PRIMARY KEY, name TEXT, category TEXT, unit_cost REAL, price REAL,
    stock INTEGER, reorder_point INTEGER, supplier TEXT, lead_days INTEGER);
CREATE TABLE IF NOT EXISTS sales_orders (id INTEGER PRIMARY KEY AUTOINCREMENT, customer TEXT, sku TEXT, qty INTEGER,
    total REAL, status TEXT, created REAL);
CREATE TABLE IF NOT EXISTS purchase_orders (id INTEGER PRIMARY KEY AUTOINCREMENT, sku TEXT, qty INTEGER, cost REAL,
    supplier TEXT, status TEXT, created REAL, reason TEXT);
"""

PRODUCTS = [
    ("WB-100", "Aero wireless earbuds", "audio", 22.0, 79.0, 140, 50, "SonicParts Ltd", 14),
    ("CH-065", "Volt 65W charger", "power", 9.5, 34.0, 35, 60, "CurrentWorks", 10),
    ("CB-200", "USB-C cable 2m", "power", 1.8, 10.5, 900, 300, "CurrentWorks", 10),
    ("WC-4K", "Nimbus 4K webcam", "video", 41.0, 129.0, 12, 25, "OptiCore", 21),
    ("KB-MX", "Flow mechanical keyboard", "input", 33.0, 99.0, 64, 30, "KeyForge", 18),
]


def seed(db: sqlite3.Connection) -> None:
    if db.execute("SELECT COUNT(*) FROM products").fetchone()[0]:
        return
    db.executemany("INSERT INTO products VALUES (?,?,?,?,?,?,?,?,?)", PRODUCTS)
    now = time.time()
    orders = [("Lumen Retail", "WB-100", 40, 2800.0), ("Acme Dental Group", "WC-4K", 10, 1290.0),
              ("Northwind Logistics", "CH-065", 120, 3840.0), ("Lumen Retail", "KB-MX", 15, 1485.0),
              ("Northwind Logistics", "CB-200", 400, 4200.0)]
    for i, (c, sku, q, t) in enumerate(orders):
        db.execute("INSERT INTO sales_orders(customer,sku,qty,total,status,created) VALUES (?,?,?,?,?,?)",
                   (c, sku, q, t, "fulfilled" if i % 2 == 0 else "open", now - i * 86400 * 3))
    db.commit()


def create_server(db_path: str | Path | None = None, role: str | None = None, seed_data: bool = True) -> MCPServer:
    db = connect("erp", db_path)
    db.executescript(SCHEMA)
    if seed_data:
        seed(db)
    guard = Guard(db, "erp", role)
    mcp = MCPServer("erp", instructions="Inventory and order management. Check stock before promising delivery.")
    mcp.db = db  # type: ignore[attr-defined]

    @mcp.tool()
    @guard()
    def list_products(category: str = "") -> list[dict[str, Any]]:
        """List products with price, stock level and reorder point (optionally by category)."""
        if category:
            return rows(db.execute("SELECT * FROM products WHERE category=? ORDER BY sku", (category,)))
        return rows(db.execute("SELECT * FROM products ORDER BY sku"))

    @mcp.tool()
    @guard()
    def check_stock(sku: str) -> dict[str, Any]:
        """Stock on hand, open-order demand and whether the SKU is below its reorder point."""
        p = db.execute("SELECT * FROM products WHERE sku=?", (sku,)).fetchone()
        if not p:
            raise ValueError(f"unknown sku {sku}")
        open_qty = db.execute("SELECT COALESCE(SUM(qty),0) FROM sales_orders WHERE sku=? AND status='open'", (sku,)).fetchone()[0]
        incoming = db.execute("SELECT COALESCE(SUM(qty),0) FROM purchase_orders WHERE sku=? AND status IN ('approved','pending_approval')",
                              (sku,)).fetchone()[0]
        available = p["stock"] - open_qty
        return {"sku": sku, "name": p["name"], "on_hand": p["stock"], "open_orders": open_qty, "available": available,
                "incoming": incoming, "reorder_point": p["reorder_point"],
                "needs_reorder": available + incoming < p["reorder_point"], "lead_days": p["lead_days"]}

    @mcp.tool()
    @guard()
    def low_stock_report() -> list[dict[str, Any]]:
        """All SKUs whose available + incoming stock is below the reorder point, with a suggested order quantity."""
        out = []
        for p in db.execute("SELECT sku, reorder_point FROM products"):
            s = check_stock(sku=p["sku"])
            if s["needs_reorder"]:
                s["suggested_qty"] = max(p["reorder_point"] * 2 - s["available"] - s["incoming"], 0)
                out.append(s)
        return out

    @mcp.tool()
    @guard(write=True)
    def create_purchase_order(sku: str, qty: int, reason: str = "") -> dict[str, Any]:
        """Raise a purchase order with the SKU's supplier. Orders over $5,000 need human approval."""
        if qty <= 0:
            raise ValueError("qty must be positive")
        p = db.execute("SELECT * FROM products WHERE sku=?", (sku,)).fetchone()
        if not p:
            raise ValueError(f"unknown sku {sku}")
        cost = round(p["unit_cost"] * qty, 2)
        status = "pending_approval" if cost > PO_APPROVAL_THRESHOLD else "approved"
        po = db.execute("INSERT INTO purchase_orders(sku,qty,cost,supplier,status,created,reason) VALUES (?,?,?,?,?,?,?)",
                        (sku, qty, cost, p["supplier"], status, time.time(), reason)).lastrowid
        db.commit()
        return {"po_id": po, "sku": sku, "qty": qty, "cost": cost, "supplier": p["supplier"], "status": status}

    @mcp.tool()
    @guard(write=True)
    def approve_purchase_order(po_id: int, approver: str) -> dict[str, Any]:
        """Human approval of a pending purchase order."""
        db.execute("UPDATE purchase_orders SET status='approved' WHERE id=? AND status='pending_approval'", (po_id,))
        db.commit()
        return rows(db.execute("SELECT * FROM purchase_orders WHERE id=?", (po_id,)))[0]

    @mcp.tool()
    @guard()
    def sales_summary(days: int = 30) -> dict[str, Any]:
        """Revenue, units and top customers/SKUs over the last N days."""
        since = time.time() - days * 86400
        tot = db.execute("SELECT COALESCE(SUM(total),0), COALESCE(SUM(qty),0), COUNT(*) FROM sales_orders WHERE created>=?",
                         (since,)).fetchone()
        top_c = rows(db.execute("SELECT customer, SUM(total) AS revenue FROM sales_orders WHERE created>=? GROUP BY customer "
                                "ORDER BY revenue DESC LIMIT 5", (since,)))
        top_s = rows(db.execute("SELECT sku, SUM(qty) AS units FROM sales_orders WHERE created>=? GROUP BY sku "
                                "ORDER BY units DESC LIMIT 5", (since,)))
        return {"days": days, "revenue": tot[0], "units": tot[1], "orders": tot[2], "top_customers": top_c, "top_skus": top_s}

    @mcp.resource("erp://inventory")
    def inventory_resource() -> str:
        """Inventory snapshot."""
        return "\n".join(f"{p['sku']} {p['name']}: {p['stock']} on hand (reorder at {p['reorder_point']})"
                         for p in list_products())

    return mcp
