# Zippto Night Owl — Data Dictionary

Cleaned analytical dataset in `data/processed/*.parquet` (DuckDB views:
`orders_clean`, `order_margins`, `experiment_assignment`, `customers`).
Schema is introspected at runtime by `src/ask_data.py` — this document is
the business-level dictionary.

## Tables

### orders_clean — one row per order row (all statuses)
| Column | Meaning |
|---|---|
| order_id | Order identifier. Refund rows are `order_id` + `-R`. |
| customer_id / store_id / rider_id | Entities. |
| city | Canonical city: Bengaluru, Mumbai, Gurugram, Hyderabad (13 raw spellings standardised). |
| created_at_ist | Order timestamp, Asia/Kolkata (UTC `legacy_pos` rows converted). |
| source_system | `app` or `legacy_pos`. |
| status | DELIVERED / REFUNDED / CANCELLED. |
| gmv / discount / delivery_fee | Order value, promo discount, delivery fee charged. |
| is_refund_row | TRUE for negative-amount refund rows; `order_key` links to parent `order_id`. |
| order_key | Parent order id for refunds; = order_id otherwise. |
| hour_ist / is_night | IST hour; **night = 00:00–04:00 IST** (`is_night=TRUE`). |
| period | `pre_launch` / `since_launch` (**since launch = on/after 28 Sep 2026**). |
| order_date / week | IST date; week 1 = 3 Aug 2026. |

### order_margins — DELIVERED orders only
All `orders_clean` columns plus the unit-economics build-up:

| Column | Meaning |
|---|---|
| net_revenue | `0.22 × (gmv − discount) + delivery_fee` (commission model). |
| refund_net_revenue | Refund adjustment attributed via `order_key`. |
| rider_cost | Hourly-band rider cost per order (₹34–₹58 by IST hour). |
| packaging_cost | ₹7 per order. |
| margin_ex_store | Margin before store-night allocation (**variable margin**). |
| store_night_orders / store_cost_alloc | ₹2,300 per store per night spread over that store-night's orders; store-nights with **zero orders still incur cost**, borne by that night's orders (≈₹70/night order). |
| margin | Final contribution margin = net_revenue + refund_adj − rider − packaging − store_alloc. |
| is_since_launch | Boolean launch-period flag (equivalent to `period='since_launch'`). |

### experiment_assignment
`customer_id`, `experiment_group` (`free_delivery` = treatment, `control`), `assigned_at`. 42,000 users randomised 28 Sep 2026 — compare **night orders per assigned user** (ITT).

### customers
`customer_id`, `city`, `signup_date`.

## Metric definitions (use exactly)

- **AOV** = AVG(gmv), delivered orders.
- **Contribution margin / order** = AVG(margin) on `order_margins`.
- **Variable margin** = AVG(margin_ex_store); fixed burden = AVG(store_cost_alloc).
- **Repeat rate** = customers with ≥2 night orders ÷ customers with ≥1 night order (since launch).
- **Orders per user** = orders ÷ distinct customers; experiment uses assigned users.
- **On-time %** = delivered_minutes ≤ promised_minutes.
- **Refund rate** = refunded GMV ÷ GMV (refund rows joined via `order_key`).
- **Night-fee breakeven** (flat fee X replacing actual fee): `X = −AVG(night margin) + AVG(night delivery_fee)` → ≈ ₹36.
- **Forecast** = damped Holt-Winters (`src/forecast.py`), not expressible in SQL.

## Out of scope
Weather, footfall, competitors, stock prices, employees, marketing spend
beyond discount/delivery_fee, app-store ratings, bugs/crashes.
