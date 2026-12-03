## Raw audit

Subscribers: (2415, 17), exact duplicates 15.

```text
                           dtype  missing  percent
subscriber_id                str        0     0.00
city                         str        0     0.00
plan_id                      str        0     0.00
tenure_months              int64        0     0.00
age                      float64       99     4.10
payment_mode                 str      116     4.80
auto_renew                   str        0     0.00
add_on_count               int64        0     0.00
monthly_recharge_inr       int64        0     0.00
hours_watched_per_week   float64        0     0.00
hd_hours_per_week        float64        0     0.00
sports_hours_per_week    float64        0     0.00
channels_watched           int64        0     0.00
support_calls_90d          int64        0     0.00
closure_request_logged       str        0     0.00
next_cycle_recharge_inr  float64      516    21.37
churned                    int64        0     0.00
```


Recharges: (13055, 6), exact duplicates 60.

```text
              dtype  missing  percent
recharge_id     str        0      0.0
subscriber_id   str        0      0.0
recharge_date   str        0      0.0
amount_inr      str        0      0.0
status          str        0      0.0
channel         str        0      0.0
```


Distinct subscriber IDs: 2400; invalid ages: 6; raw cities: 22; raw auto-renew: 6.

Distinct recharge IDs: 12995; nonnumeric amounts: 366; raw statuses: 6; orphan rows: 10.

## Cleaning

Subscribers: 2400 after removing 15 duplicates; city changed 892, auto-renew changed 695, invalid ages replaced with missing: 6. Missing age 104, payment mode 114; churned 514 (21.42%).

```text
           count
city            
Mumbai       524
Delhi        436
Chennai      391
Bengaluru    386
Hyderabad    262
Pune         245
Kolkata      156
```


```text
            count
auto_renew       
No           1355
Yes          1045
```


Recharges: 60 duplicates and 10 orphans removed; 12985 remain. Status casing changed 5099; 364 amounts rebuilt from subscriber monthly recharge; all 12985 dates parsed. Successful revenue INR 6,457,573.

```text
         count
status        
success  11442
failed    1422
pending    121
```


No missing value was imputed in Part A; fitting imputation on the whole dataset would leak test information. Amount repairs use known subscriber charges. Plans copied unchanged.

## SQL results

Q1:

```text
      plan_name    revenue  average  subscribers
0       Premium  1471199.0   860.35          339
1      Standard  1323622.0   492.60          559
2   Standard HD  1283471.0   645.61          407
3  Premium Plus  1262398.0  1075.30          228
4         Basic   782554.0   326.61          493
5    Basic Lite   334329.0   224.83          298
```


Pandas groupby confirms Premium revenue 1,471,199.

Q2: 76 subscribers, 68 with zero tenure. INNER JOIN excludes subscribers without successful matches. LEFT JOIN preserves them so NULL recharge keys reveal missing matches.

Q3:

```text
           rank_1
city             
Bengaluru      10
Chennai        10
Delhi           5
Hyderabad       5
Kolkata         2
Mumbai          6
Pune            4
```


```text
         city subscriber_id   total  ranking  dense_ranking  row_number
1475  Kolkata       TP00074  6876.0        1              1           1
1476  Kolkata       TP00917  6876.0        1              1           2
1477  Kolkata       TP00143  6582.0        3              2           3
1478  Kolkata       TP01355  6582.0        3              2           4
```


RANK returns all tied top spenders; DENSE_RANK also gives all rank-1 ties, but differs on subsequent ranks; ROW_NUMBER excludes tied winners.

Q4:

```text
  recharge_id recharge_date  amount_inr  running_total
0     R000053    2025-10-15       498.0          498.0
1     R000055    2025-12-15       498.0          996.0
2     R000056    2026-01-15       498.0         1494.0
3     R000057    2026-02-15       498.0         1992.0
4     R000058    2026-03-13       498.0         2490.0
```
