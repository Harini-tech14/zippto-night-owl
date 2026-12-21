-- Zippto Night Owl: the 12 business questions
-- All queries run on cleaned data (data/processed/*.parquet) via DuckDB.
-- Definitions: night = 00:00-04:00 IST (is_night), since_launch = period='since_launch'
-- (orders on/after 28 Sep 2026 00:00 IST). Delivered orders only unless noted.
-- Refunds are separate negative rows (order_id || '-R'); they are attributed to the
-- parent order's city / night-day segment / period through order_key.

-- Q1. Delivered orders after cleaning, all 16 weeks -------------------------
SELECT COUNT(*) AS delivered_orders
FROM orders_clean
WHERE status = 'DELIVERED';

-- Q2. Net GMV by city since launch, ranked ----------------------------------
WITH base AS (
    SELECT city, SUM(gmv) AS gmv
    FROM orders_clean
    WHERE status = 'DELIVERED' AND period = 'since_launch'
    GROUP BY city
),
refunds AS (
    SELECT d.city, SUM(r.gmv) AS refund_gmv   -- refund gmv is already negative
    FROM orders_clean r
    JOIN orders_clean d ON r.order_key = d.order_id
    WHERE r.is_refund_row AND d.period = 'since_launch'
    GROUP BY d.city
)
SELECT b.city,
       ROUND(b.gmv, 2)                                   AS gmv,
       ROUND(COALESCE(f.refund_gmv, 0), 2)               AS refunds,
       ROUND(b.gmv + COALESCE(f.refund_gmv, 0), 2)       AS net_gmv
FROM base b
LEFT JOIN refunds f ON f.city = b.city
ORDER BY net_gmv DESC;

-- Q3. Share of orders since launch that are night orders --------------------
SELECT ROUND(100.0 * SUM(is_night::INT) / COUNT(*), 2) AS night_share_pct
FROM orders_clean
WHERE status = 'DELIVERED' AND period = 'since_launch';

-- Q4. Average order value (GMV), night vs day, since launch ------------------
SELECT CASE WHEN is_night THEN 'night' ELSE 'day' END AS segment,
       COUNT(*)          AS orders,
       ROUND(AVG(gmv), 2) AS aov_gmv,
       ROUND(SUM(gmv), 2) AS total_gmv
FROM orders_clean
WHERE status = 'DELIVERED' AND period = 'since_launch'
GROUP BY is_night
ORDER BY segment;

-- Q5. On-time % (delivered_minutes <= promised_minutes), night vs day --------
SELECT CASE WHEN is_night THEN 'night' ELSE 'day' END AS segment,
       COUNT(*) AS orders,
       ROUND(100.0 * SUM((delivered_minutes <= promised_minutes)::INT)
             / COUNT(*), 2) AS on_time_pct
FROM orders_clean
WHERE status = 'DELIVERED' AND period = 'since_launch'
GROUP BY is_night
ORDER BY segment;

-- Q6. Contribution margin per order, night vs day, since launch --------------
-- margin = net_revenue + refund_adj - rider_cost - packaging - store_cost_alloc
-- (unallocated store-night cost is zero in this dataset; see unit_economics.py)
SELECT CASE WHEN is_night THEN 'night' ELSE 'day' END AS segment,
       COUNT(*) AS orders,
       ROUND(SUM(margin), 2)  AS total_margin,
       ROUND(AVG(margin), 2)  AS margin_per_order
FROM order_margins
WHERE is_since_launch
GROUP BY is_night
ORDER BY segment;

-- Q7. City with the most negative night CM per order ------------------------
SELECT city,
       COUNT(*)        AS night_orders,
       ROUND(AVG(margin), 2) AS night_margin_per_order
FROM order_margins
WHERE is_since_launch AND is_night
GROUP BY city
ORDER BY night_margin_per_order ASC;

-- Q8. Night repeat rate -------------------------------------------------------
WITH night_customers AS (
    SELECT customer_id, COUNT(*) AS night_orders
    FROM orders_clean
    WHERE status = 'DELIVERED' AND period = 'since_launch' AND is_night
    GROUP BY customer_id
)
SELECT COUNT(*)                                        AS customers_with_night_order,
       SUM((night_orders >= 2)::INT)                   AS customers_with_2plus,
       ROUND(100.0 * SUM((night_orders >= 2)::INT) / COUNT(*), 2) AS repeat_rate_pct
FROM night_customers;

-- Q9. Refund rate (refunded GMV / GMV), night vs day, since launch ------------
WITH base AS (
    SELECT is_night, SUM(gmv) AS gmv
    FROM orders_clean
    WHERE status = 'DELIVERED' AND period = 'since_launch'
    GROUP BY is_night
),
refunds AS (
    SELECT d.is_night, SUM(ABS(r.gmv)) AS refunded_gmv
    FROM orders_clean r
    JOIN orders_clean d ON r.order_key = d.order_id
    WHERE r.is_refund_row AND d.period = 'since_launch'
    GROUP BY d.is_night
)
SELECT CASE WHEN b.is_night THEN 'night' ELSE 'day' END AS segment,
       ROUND(b.gmv, 2)                                  AS gmv,
       ROUND(COALESCE(f.refunded_gmv, 0), 2)            AS refunded_gmv,
       ROUND(100.0 * COALESCE(f.refunded_gmv, 0) / b.gmv, 3) AS refund_rate_pct
FROM base b
LEFT JOIN refunds f ON f.is_night = b.is_night
ORDER BY segment;

-- Q10 & Q11 are produced by the cleaning pipeline (src/data_cleaning.py):
--   Q10 duplicate order rows removed : cleaning_log.json -> duplicate_order_rows_removed
--   Q11 raw rows with UTC timestamps : cleaning_log.json -> rows_utc_timestamp
--   (equivalently: SELECT COUNT(*) FROM read_csv('data/raw/orders.csv',
--     columns={'created_at':'VARCHAR'}) WHERE created_at LIKE '%Z')

-- Q12. Night orders per assigned user, free_delivery vs control, since launch -
WITH night_orders AS (
    SELECT customer_id, COUNT(*) AS night_orders
    FROM orders_clean
    WHERE status = 'DELIVERED' AND period = 'since_launch' AND is_night
    GROUP BY customer_id
)
SELECT e.experiment_group,
       COUNT(*)                                        AS assigned_users,
       COALESCE(SUM(n.night_orders), 0)                AS total_night_orders,
       ROUND(COALESCE(SUM(n.night_orders), 0) / COUNT(*), 4) AS night_orders_per_user
FROM experiment_assignment e
LEFT JOIN night_orders n ON n.customer_id = e.customer_id
GROUP BY e.experiment_group
ORDER BY e.experiment_group;
-- % lift = (free_delivery - control) / control * 100  (computed in analysis.py)
