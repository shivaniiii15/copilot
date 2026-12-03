## Framing

| Question | Answer |
|---|---|
| Decision | Flag April churn risk |
| Actor | Retention desk offers appropriate support |
| Target | churned |
| Type | Binary category |
| Costs | False negative INR 1,200; false positive INR 300 |

Churn: 514/2400 (21.42%); missing recency: 76. Split sizes and churners: [(1440, 308), (480, 103), (480, 103)]

Train fits models and preprocessing; validation selects thresholds/models; test is untouched until final evaluation.

## Leakage

```text
                 accuracy  precision    recall        f1   tn  fp  fn  tp   cost
with leakage     0.983333   0.961165  0.961165  0.961165  373   4   4  99   6000
without leakage  0.822917   0.628571  0.427184  0.508671  351  26  59  44  78600
```


closure_request_logged and next_cycle_recharge_inr are not known at snapshot. They expose the outcome, inflating validation performance and cannot be deployed.

Preprocessing output columns 31, median age 38.0, training mean tenure 22.6528, full mean 22.4600. Training sample differs from full population.

## Baseline and overfitting

```text
          accuracy  precision    recall       f1   tn  fp   fn  tp    cost
majority  0.785417    0.00000  0.000000  0.00000  377   0  103   0  123600
logistic  0.833333    0.64557  0.495146  0.56044  349  28   52  51   70800
```


```text
        train_accuracy  validation_f1
tree               1.0       0.459459
forest             1.0       0.508671
```


```text
   depth  train_accuracy  validation_f1
0      1        0.814583       0.433862
1      2        0.831944       0.412903
2      3        0.838889       0.407643
3      4        0.843750       0.421687
4      5        0.862500       0.528846
5      6        0.882639       0.544601
6      7        0.907639       0.502370
7      8        0.924306       0.489270
8      9        0.943750       0.460829
9     10        0.956944       0.440367
```


The growing train/validation gap signals overfitting. Greedy splits fit idiosyncratic noise as depth increases.

## Cross-validation

logistic: 5 combinations, 25 CV fits, best {'model__C': 100}, mean F1 0.5073, std 0.0352.

forest: 45 combinations, 225 CV fits, best {'model__max_depth': 8, 'model__max_features': 5, 'model__n_estimators': 100}, mean F1 0.4342, std 0.0602.

logistic is more consistent (lower fold SD), indicating less sensitivity to training sample composition.

## Validation thresholds

logistic

```text
    threshold    cost
0        0.10   65400
1        0.15   61200
2        0.20   56400
3        0.25   60600
4        0.30   61500
5        0.35   62400
6        0.40   63900
7        0.45   66600
8        0.50   72300
9        0.55   75300
10       0.60   79500
11       0.65   80400
12       0.70   85800
13       0.75   88500
14       0.80   91800
15       0.85   98400
16       0.90  109200
```


Selected threshold 0.20, validation cost INR 56,400.

forest

```text
    threshold    cost
0        0.10   75000
1        0.15   63900
2        0.20   55800
3        0.25   56400
4        0.30   51900
5        0.35   57300
6        0.40   57900
7        0.45   66000
8        0.50   75600
9        0.55   88500
10       0.60  102000
11       0.65  105900
12       0.70  109200
13       0.75  117600
14       0.80  122400
15       0.85  122400
16       0.90  123600
```


Selected threshold 0.30, validation cost INR 51,900.

Selected forest using validation cost only. Logistic regression is easier to explain through signed coefficients; random forests capture nonlinear interactions. Validation cost is aligned with the actual asymmetric loss and takes precedence.

## Held-out test

```text
          accuracy  precision    recall        f1     tn     fp    fn    tp     cost
logistic  0.752083   0.457447  0.834951  0.591065  275.0  102.0  17.0  86.0  51000.0
forest    0.802083   0.528571  0.718447  0.609053  311.0   66.0  29.0  74.0  54600.0
```


No action: INR 123,600; all offers: INR 113,100. Selected model passes bars: True.

## Interpretation

```text
                        importance
num__support_calls_90d    0.198362
num__recency_days         0.089598
num__tenure_months        0.081536
num__n_success_6m         0.078714
num__hd_hours_per_week    0.067103
```


```text
                        coefficient
num__support_calls_90d     1.074682
num__tenure_months        -0.511159
num__n_failed_6m           0.211074
```


More support calls and failed payments indicate friction; longer tenure suggests loyalty; recharge recency captures engagement, and successful recharge count reflects continuity. Importance is association, not causality.

Reload reproduces original predictions exactly. No imputer, scaler, encoder or threshold search saw test rows; training and CV first, validation selection second, final test evaluation last. The deliberately leaky experiment was diagnostic only.