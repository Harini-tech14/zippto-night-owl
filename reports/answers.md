# Zippto Night Owl - Answers to the 12 business questions

| # | Question | Answer | Methodology |
|---|----------|--------|-------------|
| 1 | delivered orders (all 16 weeks) | 316,981 | COUNT(*) on cleaned orders_clean where status='DELIVERED' |
| 2 | net GMV by city since launch (ranked) | Bengaluru: 32,123,772; Mumbai: 29,164,027; Gurugram: 17,017,373; Hyderabad: 16,815,853 | SUM(gmv) of delivered orders since launch minus linked refund rows, grouped by city, ranked desc (see sql Q2) |
| 3 | night share of orders since launch | 16.89% | night delivered / all delivered since launch |
| 4 | AOV (GMV) night vs day since launch | night: Rs 475 (n=29,343); day: Rs 575 (n=144,383) | AVG(gmv) of delivered orders since launch by is_night |
| 5 | on-time % night vs day since launch | night: 80.31%; day: 66.58% | share with delivered_minutes <= promised_minutes |
| 6 | contribution margin per order night vs day | day: Rs 94.88/order (total Rs 13,699,482, n=144,383); night: Rs -24.36/order (total Rs -714,893, n=29,343) | unit_economics.py margin incl. store-night allocation |
| 7 | city with most negative night CM/order | Hyderabad (Rs -54.67/order, n=5,061) | AVG(margin) over night orders since launch by city, asc |
| 8 | night repeat rate | 85.72% (7,687 of 8,968 customers) | customers with >=1 night order since launch; share with >=2 |
| 9 | refund rate night vs day (refunded GMV/GMV) | day: 1.81%; night: 2.719% | ABS(refund gmv) attributed to parent order segment / GMV |
| 10 | duplicate order rows removed | 3,685 (2,558 same-order_id variants + 1,127 byte-identical) | rows dropped by dedupe in src/data_cleaning.py |
| 11 | raw rows with UTC timestamps | 102,224 | COUNT of created_at ending in 'Z' (source_system='legacy_pos') |
| 12 | night orders per assigned user + % lift | free_delivery: 0.7467/user (15,754 orders, 21,098 users); control: 0.6501/user (13,589 orders, 20,902 users); lift = +14.86% | night delivered orders since launch / assigned users, per experiment group |