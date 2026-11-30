"""Daily complaint-count series built from the marts.

Three levels, all on one shared calendar with zeros filled in:
- company_product: one series per company x product
- product: one per product, summed over companies
- total: everything

Counts are by date_received, the day the consumer filed the complaint.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import duckdb
import numpy as np

LEVELS = ("company_product", "product", "total")


@dataclass
class Series:
    series_id: str
    level: str
    company: str | None
    product: str | None
    counts: np.ndarray  # float, one value per calendar day

    @property
    def total(self) -> float:
        return float(self.counts.sum())


def series_id(level: str, company: str | None, product: str | None) -> str:
    if level == "total":
        return "total"
    if level == "product":
        return f"product|{product}"
    return f"company_product|{company}|{product}"


def calendar(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


DAILY_SQL = """
SELECT d.date_day AS day, co.company_name AS company, p.product, count(*) AS n
FROM marts.fct_complaints f
JOIN marts.dim_date d     ON d.date_key = f.date_received_key
JOIN marts.dim_company co ON co.company_key = f.company_key
JOIN marts.dim_product p  ON p.product_key = f.product_key
WHERE d.date_day BETWEEN ? AND ?
GROUP BY ALL
"""


def load_daily_counts(con: duckdb.DuckDBPyConnection, start: date | None = None,
                      end: date | None = None) -> tuple[list[date], list[tuple[date, str, str, int]]]:
    """(calendar, rows of (day, company, product, n)) from the marts."""
    if start is None or end is None:
        lo, hi = con.execute(
            "SELECT min(d.date_day), max(d.date_day) FROM marts.fct_complaints f "
            "JOIN marts.dim_date d ON d.date_key = f.date_received_key").fetchone()
        start, end = start or lo, end or hi
    rows = con.execute(DAILY_SQL, [start, end]).fetchall()
    return calendar(start, end), rows


def build_series(days: list[date], rows: list[tuple[date, str, str, int]]) -> list[Series]:
    """Every company x product series plus the product and total rollups."""
    index = {d: i for i, d in enumerate(days)}
    n = len(days)
    cp: dict[tuple[str, str], np.ndarray] = {}
    prod: dict[str, np.ndarray] = {}
    total = np.zeros(n)
    for day, company, product, count in rows:
        i = index.get(day)
        if i is None:
            continue
        cp.setdefault((company, product), np.zeros(n))[i] += count
        prod.setdefault(product, np.zeros(n))[i] += count
        total[i] += count

    out = [Series(series_id("company_product", c, p), "company_product", c, p, y)
           for (c, p), y in cp.items()]
    out += [Series(series_id("product", None, p), "product", None, p, y) for p, y in prod.items()]
    out.append(Series("total", "total", None, None, total))
    return out
