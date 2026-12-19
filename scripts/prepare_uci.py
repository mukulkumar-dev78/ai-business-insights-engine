"""Build the fact table for the second business: UCI Online Retail II (UK gift wholesaler).

Purpose: prove the analyst is domain-agnostic - same code, only a new YAML file.

Because every metric is SUM(numerator)/SUM(denominator), the raw 1M invoice lines
can be pre-aggregated into a small cube (week x market x country x customer type x
product) without losing anything: sums of sums are exact. This keeps the app light
enough for free hosting.

Cleaning (documented choices):
- drop exact duplicate lines, lines with price <= 0, and non-product codes
  (postage, fees, manual adjustments);
- cancellations (invoice starting with 'C') are kept as `cancelled_value`;
- orders = distinct invoices, counted on each invoice's first line so they stay additive;
- customer type: new (first purchase week) / returning / guest (no customer id);
- full Monday-start weeks 2009-12-07 .. 2011-12-04.
"""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW = (ROOT / "data" / "raw" / "uci" / "retail.parquet").as_posix()
OUT = ROOT / "data" / "processed" / "uci_retail.parquet"
NON_PRODUCT = ("POST", "DOT", "M", "D", "C2", "BANK CHARGES", "AMAZONFEE", "ADJUST", "ADJUST2",
               "S", "CRUK", "PADS", "B", "TEST001", "TEST002", "gift_0001_10", "gift_0001_20")
EU = ("EIRE", "Germany", "France", "Netherlands", "Spain", "Belgium", "Switzerland", "Portugal",
      "Italy", "Sweden", "Austria", "Denmark", "Norway", "Finland", "Poland", "Cyprus", "Greece",
      "Channel Islands", "Iceland", "Lithuania", "Malta", "Czech Republic", "Croatia", "Estonia",
      "Latvia", "Slovakia", "Slovenia", "Bulgaria", "Romania", "Hungary", "European Community")


def main() -> None:
    con = duckdb.connect()
    np_list = ", ".join(f"'{c}'" for c in NON_PRODUCT)
    eu_list = ", ".join(f"'{c}'" for c in EU)
    con.execute(f"""
    CREATE TABLE lines AS
    SELECT DISTINCT * FROM '{RAW}'
    WHERE Price > 0 AND StockCode NOT IN ({np_list})
      AND InvoiceDate >= TIMESTAMP '2009-12-07' AND InvoiceDate < TIMESTAMP '2011-12-05'
    """)
    con.execute("""
    CREATE TABLE fact_lines AS
    WITH l AS (
        SELECT *, CAST(date_trunc('week', InvoiceDate) AS DATE) AS week,
               starts_with(Invoice, 'C') AS is_cancel,
               ROW_NUMBER() OVER (PARTITION BY Invoice ORDER BY Quantity * Price DESC) AS rk
        FROM lines
    ),
    first_week AS (
        SELECT "Customer ID" AS cid, MIN(CAST(date_trunc('week', InvoiceDate) AS DATE)) AS fw
        FROM lines WHERE "Customer ID" IS NOT NULL AND NOT starts_with(Invoice, 'C') GROUP BY 1
    ),
    top_products AS (
        SELECT StockCode FROM lines WHERE NOT starts_with(Invoice, 'C')
        GROUP BY 1 ORDER BY SUM(Quantity * Price) DESC LIMIT 200
    ),
    names AS (SELECT StockCode, mode(Description) AS name FROM lines GROUP BY 1)
    SELECT l.week,
           CASE WHEN Country = 'United Kingdom' THEN 'UK'
                WHEN Country IN (""" + eu_list + """) THEN 'Europe' ELSE 'Rest of world' END AS market,
           Country AS country,
           CASE WHEN "Customer ID" IS NULL THEN 'guest'
                WHEN fw.fw = l.week THEN 'new' ELSE 'returning' END AS customer_type,
           CASE WHEN tp.StockCode IS NOT NULL THEN COALESCE(n.name, l.StockCode) ELSE 'Other products' END AS product,
           CASE WHEN NOT is_cancel THEN Quantity * Price ELSE 0 END AS revenue,
           CASE WHEN is_cancel THEN -Quantity * Price ELSE 0 END AS cancelled_value,
           CASE WHEN NOT is_cancel AND rk = 1 THEN 1 ELSE 0 END AS orders,
           CASE WHEN NOT is_cancel THEN Quantity ELSE 0 END AS units
    FROM l
    LEFT JOIN first_week fw ON fw.cid = l."Customer ID"
    LEFT JOIN top_products tp ON tp.StockCode = l.StockCode
    LEFT JOIN names n ON n.StockCode = l.StockCode
    """)
    con.execute("""
    CREATE TABLE cube AS
    SELECT week, market, country, customer_type, product,
           SUM(revenue) AS revenue, SUM(cancelled_value) AS cancelled_value,
           SUM(orders) AS orders, SUM(units) AS units
    FROM fact_lines GROUP BY ALL
    """)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY cube TO '{OUT.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
    print(con.execute("""SELECT COUNT(*) AS cube_rows, COUNT(DISTINCT week) AS n_weeks, MIN(week) AS first_week,
                         MAX(week) AS last_week, ROUND(SUM(revenue)) AS revenue, SUM(orders) AS n_orders,
                         ROUND(SUM(cancelled_value) / SUM(revenue), 4) AS cancel_share FROM cube""").df().to_string())
    print("source lines:", con.execute("SELECT COUNT(*) FROM lines").fetchall()[0][0])
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
