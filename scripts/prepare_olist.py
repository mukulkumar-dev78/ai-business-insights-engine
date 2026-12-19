"""Build one clean order-level table from the 8 raw Olist CSVs.

Output: data/processed/olist_orders.parquet  (one row per order)

Design choices (documented so they can be defended in an interview):
- Grain = order. Category / seller of an order = those of its most expensive item
  (~10% of orders have >1 item; almost all of them share one category).
- Revenue = sum of item prices (excludes freight), the usual "GMV" definition.
- Review = latest review per order (a few orders have several reviews).
- Window = full Monday-start weeks from 2017-01-02 to 2018-08-19.
  Before 2017 the data is a trickle (platform launch); from 2018-08-22 the export
  tapers off (daily orders fall from ~250 to ~0), so the last full week is 2018-08-13.
"""
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW = (ROOT / "data" / "raw" / "olist").as_posix()
OUT = ROOT / "data" / "processed" / "olist_orders.parquet"

REGIONS = {
    "North": ["AC", "AP", "AM", "PA", "RO", "RR", "TO"],
    "Northeast": ["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"],
    "Central-West": ["DF", "GO", "MT", "MS"],
    "Southeast": ["ES", "MG", "RJ", "SP"],
    "South": ["PR", "RS", "SC"],
}


def main() -> None:
    con = duckdb.connect()
    for t in ["customers", "order_items", "order_payments", "order_reviews",
              "orders", "products", "sellers"]:
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_csv_auto('{RAW}/olist_{t}_dataset.csv', header=true)")
    con.execute(f"CREATE VIEW cat_tr AS SELECT * FROM read_csv_auto('{RAW}/product_category_name_translation.csv', header=true)")
    region_rows = ", ".join(f"('{s}', '{r}')" for r, states in REGIONS.items() for s in states)
    con.execute(f"CREATE TABLE region_map(state VARCHAR, region VARCHAR); INSERT INTO region_map VALUES {region_rows}")

    con.execute("""
    CREATE TABLE fact AS
    WITH items AS (
        SELECT i.order_id, i.price, i.freight_value, i.seller_id,
               COALESCE(t.product_category_name_english, p.product_category_name, 'unknown') AS category,
               ROW_NUMBER() OVER (PARTITION BY i.order_id ORDER BY i.price DESC, i.order_item_id) AS rk
        FROM order_items i
        LEFT JOIN products p USING (product_id)
        LEFT JOIN cat_tr t ON t.product_category_name = p.product_category_name
    ),
    item_agg AS (
        SELECT order_id, COUNT(*) AS n_items, SUM(price) AS revenue, SUM(freight_value) AS freight,
               MAX(CASE WHEN rk = 1 THEN category END) AS product_category,
               MAX(CASE WHEN rk = 1 THEN seller_id END) AS seller_id
        FROM items GROUP BY order_id
    ),
    pay AS (
        SELECT order_id, arg_max(payment_type, payment_value) AS payment_type,
               MAX(payment_installments) AS installments
        FROM order_payments GROUP BY order_id
    ),
    rev AS (
        SELECT order_id, arg_max(review_score, review_creation_date) AS review_score
        FROM order_reviews GROUP BY order_id
    )
    SELECT o.order_id,
           o.order_purchase_timestamp AS purchase_ts,
           CAST(date_trunc('week', o.order_purchase_timestamp) AS DATE) AS week,
           o.order_status AS status,
           c.customer_unique_id AS customer_id,
           c.customer_state, rm.region AS customer_region,
           s.seller_state,
           a.product_category, a.seller_id, a.n_items, a.revenue, a.freight,
           p.payment_type, p.installments,
           r.review_score,
           (o.order_status = 'delivered') AS is_delivered,
           CASE WHEN o.order_delivered_customer_date IS NULL THEN NULL
                ELSE o.order_delivered_customer_date > o.order_estimated_delivery_date END AS is_late,
           date_diff('hour', o.order_purchase_timestamp, o.order_delivered_customer_date) / 24.0 AS delivery_days
    FROM orders o
    JOIN customers c USING (customer_id)
    JOIN item_agg a USING (order_id)
    LEFT JOIN sellers s ON s.seller_id = a.seller_id
    LEFT JOIN region_map rm ON rm.state = c.customer_state
    LEFT JOIN pay p USING (order_id)
    LEFT JOIN rev r USING (order_id)
    WHERE o.order_purchase_timestamp >= TIMESTAMP '2017-01-02'
      AND o.order_purchase_timestamp <  TIMESTAMP '2018-08-20'
    """)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY fact TO '{OUT.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")

    print(con.execute("""SELECT COUNT(*) AS n_orders, COUNT(DISTINCT week) AS n_weeks, MIN(week) AS first_week, MAX(week) AS last_week,
                         ROUND(SUM(revenue)) AS revenue, COUNT(DISTINCT product_category) AS n_cats,
                         COUNT(DISTINCT seller_id) AS n_sellers, SUM(CAST(region IS NULL AS INT)) AS no_region
                         FROM fact LEFT JOIN region_map ON state = customer_state""").df().to_string())
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
