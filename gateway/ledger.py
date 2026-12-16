"""Usage and budgets in SQLite, so a restart does not reset what a client has spent today."""
from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime


class BudgetExceeded(Exception):
    pass


class Ledger:
    """Money is reserved before a call and corrected after it.

    Checking the budget only after the answer would let parallel requests pass the check together
    and overspend.
    """

    def __init__(self, path: str = ":memory:", today=lambda: datetime.now(UTC).date().isoformat()):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.lock, self.today = threading.Lock(), today
        self.db.execute("""CREATE TABLE IF NOT EXISTS usage(id INTEGER PRIMARY KEY, day TEXT, client TEXT, route TEXT, target TEXT, status TEXT,
                           attempts INTEGER, cached INTEGER, prompt_tokens INTEGER, completion_tokens INTEGER, cost REAL, ms REAL)""")
        self.db.execute("CREATE INDEX IF NOT EXISTS by_client ON usage(client, day)")

    def spent(self, client: str) -> float:
        return self.db.execute("SELECT COALESCE(SUM(cost), 0) FROM usage WHERE client = ? AND day = ?", (client, self.today())).fetchone()[0]

    def reserve(self, client: str, route: str, estimate: float, budget: float) -> int:
        with self.lock:
            if self.spent(client) + estimate > budget:
                raise BudgetExceeded
            return self.db.execute("INSERT INTO usage(day, client, route, status, attempts, cached, prompt_tokens, completion_tokens, cost, ms) VALUES(?, ?, ?, 'running', 0, 0, 0, 0, ?, 0)",
                                   (self.today(), client, route, estimate)).lastrowid

    def settle(self, row: int, *, target: str | None, status: str, attempts: int, cost: float, ms: float, prompt_tokens=0, completion_tokens=0, cached=False):
        with self.lock:
            self.db.execute("UPDATE usage SET target=?, status=?, attempts=?, cached=?, prompt_tokens=?, completion_tokens=?, cost=?, ms=? WHERE id=?",
                            (target, status, attempts, cached, prompt_tokens, completion_tokens, cost, ms, row))

    def summary(self) -> list[dict]:
        cursor = self.db.execute("""SELECT client, COUNT(*) requests, SUM(status = 'ok') ok, SUM(cached) cached, SUM(attempts > 1) more_than_one_call,
                                    SUM(prompt_tokens) prompt_tokens, SUM(completion_tokens) completion_tokens, SUM(cost) cost FROM usage WHERE day = ? GROUP BY client ORDER BY client""", (self.today(),))
        names = [c[0] for c in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor]

    def targets(self) -> list[dict]:
        rows = self.db.execute("SELECT target, COUNT(*), AVG(ms) FROM usage WHERE day = ? AND status = 'ok' AND cached = 0 GROUP BY target", (self.today(),))
        return [{"target": t, "answered": n, "mean_ms": ms} for t, n, ms in rows]
