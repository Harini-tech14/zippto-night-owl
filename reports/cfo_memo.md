# CFO Memo — Zippto Night Owl (00:00–04:00 IST delivery)

**To:** CFO · **From:** Data Analytics · **Date:** 21 Dec 2026 · **Decision window:** 8 weeks of post-launch data, 4 cities

## Decision: MODIFY — do not kill night delivery yet, but fix the unit economics before scaling the promo

Night orders are **margin-negative today (−₹24.4/order, −₹7.1 lakh since launch)**, driven almost entirely by the ₹2,300/night store fixed cost. But night customers are the stickiest segment we have, and the free-delivery experiment proves demand responds to incentives. The problem is pricing, not the concept.

## Three strongest findings

1. **Night loses money per order; day pays for it.** Since launch: night = 29,343 orders, ₹139L GMV, **−₹24.36/order** (−₹7.15L total). Day = 144,383 orders, ₹831L GMV, **+₹94.88/order** (+₹1.37Cr). Night is negative in **every city** — worst Hyderabad −₹54.7, Gurugram −₹53.5, Mumbai −₹12.3, Bengaluru −₹4.7 (near breakeven). Night's *variable* margin before store cost is actually **+₹45.9/order** — the ₹2,300/store-night fixed cost (₹70/night-order) flips it negative.

2. **Night builds habit better than day.** Night repeat rate = **85.7%** (7,687 of 8,968 night customers ordered ≥2 nights). Night on-time delivery is **80.3% vs 66.6%** for day — the night operation is *better run* than daytime. Night AOV is lower (₹475 vs ₹575) and refund rate higher (2.72% vs 1.81% of GMV), but neither explains the gap — fixed store cost does.

3. **Free delivery works for frequency, not profit — and the effect is decaying.** Night orders per assigned user: **0.747 vs 0.650 (+14.9% lift, p≈2e-10, 95% CI +10.3–19.4%)**. Conversion is unchanged (~89.5% both arms) — the fee waiver shifts *when* existing customers order, mostly into the money-losing window. Margin per user is **lower** in the treatment arm (₹302 vs ₹316, p≈4e-6). Weekly lift narrows steadily (week 9: +37% → week 16: ~0%) — a classic novelty effect that is fading.

## City observations
Bengaluru is closest to breakeven (−₹4.7/order) — candidate for a pilot of higher night fees or smaller store footprint. Hyderabad and Gurugram should be reviewed for store-night cost or demand density first.

## Risks & limitations
- 8 weeks of data; night demand may be seasonal (winter/festive skew untested).
- Repeat-rate is correlational — night users may simply be heavier users overall.
- If night is stopped, we lose the habit-building channel; the day-business may not recover that frequency.
- Margin excludes marketing/subsidy costs beyond the delivery fee.

## Recommended next steps
1. **Re-price night**: test a night delivery fee (or higher platform fee) in Bengaluru + one weak city; target ≥₹25/order margin.
2. **Renegotiate store-night cost** or convert to demand-gated staffing (open night shift only when ≥N orders booked).
3. **Keep the experiment running** to confirm the novelty decay; do not expand free delivery to 100%.
4. Revisit in 4 weeks with the demand forecast (week 16+ trajectory is flat-to-declining).
