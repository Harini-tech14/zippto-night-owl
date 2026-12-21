# Data Quality Report — Zippto Night Owl

Pipeline: `src/data_cleaning.py` → `data/processed/orders_clean.parquet`
Raw rows: **340,249** → Cleaned rows: **335,647** (delivered 316,981 · refunded 10,005 · cancelled 8,661)

| # | Issue | Rows affected | Action | Before → After |
|---|-------|---------------|--------|----------------|
| 1 | Duplicate order rows | 3,685 rows removed (2,558 same-`order_id` variants + 1,127 byte-identical) | Kept one row per `order_id` after normalisation; verified 0 conflicting business values within any `order_id` group | 339,332 non-test rows → 335,647 |
| 2 | Mixed UTC / IST timestamps | 102,224 rows (`source_system='legacy_pos'`, ISO `...Z`) | Parsed as UTC, converted to IST (+5:30). `app` rows (238,025) are already IST. Night classification (00:00–04:00 IST) only correct after this step — e.g. `01:30 IST` = `20:00Z` previous day | 340,249 → all timestamps IST-aware |
| 3 | City spelling variants | 13 raw variants → 4 canonical cities | `mumbai`/`Bombay`→Mumbai, `bengaluru `/`Bangalore`/`BLR`→Bengaluru, `Gurgaon`/`gurugram`→Gurugram, `hyderabad `/`Hyd`→Hyderabad | 13 variants → 4 cities |
| 4 | Refunds as separate rows | 10,005 refund rows (`order_id` + `-R`, negative GMV, status `REFUNDED`) | Kept as separate rows; never counted as delivered orders; attributed to parent order via `order_key` for net GMV / refund rate / margin | — |
| 5 | Test orders | 917 rows (`is_test=True`: 886 DELIVERED, 31 CANCELLED) | Dropped entirely | 340,249 → 339,332 |
| 6 | Missing `delivered_minutes` | 18,921 rows — all REFUNDED/CANCELLED | Expected; all DELIVERED rows have it (validated) | — |
| 7 | Data types | `gmv`, `discount`, `delivery_fee`, `promised_minutes`, `delivered_minutes` read as strings | Cast to numeric | — |

## Derived fields
- `created_at_ist` (tz-aware), `hour_ist`, `is_night` (hour 0–3), `order_date`, `week` (week 1 = 3 Aug 2026), `period` (`since_launch` ≥ 28 Sep 2026 00:00 IST), `order_key` (order_id minus `-R`), `hour_band`.

## Consistency checks (all pass — `reports/validation_results.csv`, 17/17)
- Row-count reconciliation: 340,249 − 917 test − 3,685 dup = 335,647 ✓
- `order_id` unique after cleaning ✓
- Night orders occur **only** at `night_enabled` stores and **only** since launch ✓
- Every refund row links to a delivered parent order; refund GMV all negative ✓
- Store-night allocation fully reconciles: ₹2,060,800 = 16 stores × 56 nights × ₹2,300, all 896 store-nights had ≥1 order ✓
- Margin recomputes from cost files to the paisa ✓
- Experiment split 50.2% / 49.8%; every ordering customer is assigned ✓

## Known limitations
- Dedupe keeps the first row per `order_id`; duplicates were verified identical on all business columns after normalisation, so the choice is immaterial.
- Refund GMV does not always equal the parent order's GMV (partial refunds); refunds are netted at face value.
- Store-night cost is allocated only to night-window orders at night-enabled stores; day orders bear none of it.
