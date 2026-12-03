## Clustering

```text
   K      inertia  silhouette
0  2  3728.218940    0.419924
1  3  2812.958403    0.346376
2  4  2193.933175    0.340011
3  5  1781.092128    0.343365
4  6  1502.475819    0.344029
5  7  1292.830431    0.363811
6  8  1191.416878    0.335532
```


K=4 balances diminishing inertia improvements, similar silhouettes at K=3–5 and actionable subscriber groups. More centroids can reduce within-cluster distance; K=2 has broad separation and therefore stronger silhouette. Neither alone captures operational usefulness.

```text
            size     tenure      hours    recharge  churn_rate         name
segment_id                                                                 
0            593  23.583474   7.077066  301.325464    0.224283       Budget
1            543  34.162063  22.238858  559.727440    0.134438  Established
2            480  34.202083  33.638958  942.322917    0.106250      Premium
3            784   6.316327  14.850765  513.507653    0.327806      At-Risk
```


Premium: protect service quality; At-Risk: proactive onboarding and support; Budget: affordable plans; Established: maintain engagement. Cluster IDs are arbitrary, not ranks.

New subscriber scaled coordinates [-1.2062717123344837, -0.3225807268903117, -0.1428915153519913]; Euclidean distances [1.7082664758029578, 2.0936650109779604, 3.1170353547743073, 0.15294718585367348]; nearest 3, At-Risk, confirmed by predict.

## Spend modelling

```text
                        hours_watched_per_week  hd_hours_per_week  sports_hours_per_week  channels_watched
hours_watched_per_week                1.000000           0.978803               0.946901          0.937840
hd_hours_per_week                     0.978803           1.000000               0.926689          0.920845
sports_hours_per_week                 0.946901           0.926689               1.000000          0.891373
channels_watched                      0.937840           0.920845               0.891373          1.000000
```


[('hours_watched_per_week', 'hd_hours_per_week', np.float64(0.9788)), ('hours_watched_per_week', 'sports_hours_per_week', np.float64(0.9469)), ('hours_watched_per_week', 'channels_watched', np.float64(0.9378)), ('hd_hours_per_week', 'sports_hours_per_week', np.float64(0.9267)), ('hd_hours_per_week', 'channels_watched', np.float64(0.9208))]

Spend train/test sizes: 1508/378.

```text
    model  alpha     cv_r2   test_r2        mae       rmse
0  linear    NaN  0.994115  0.992995  20.156735  24.701481
1   ridge   0.01  0.994115  0.992995  20.156357  24.701032
2   lasso   0.10  0.994121  0.993025  20.113494  24.648755
```


Lasso zeros: ['tenure_months', 'hours_watched_per_week', 'channels_watched']. L1 penalty eliminates some redundant predictors by shrinking coefficients to zero. Correlated signals can substitute for each other, so a zero coefficient does not mean no business relevance.

Population coefficient SD (ddof=0): {'linear': 1.9451437152262914, 'ridge': 0.8955216720003409}. Ridge stabilizes coefficients by shrinking correlated predictors; individual OLS coefficients are sensitive to sampling.

## Revenue at risk

```text
    subscriber_id  churn_probability  predicted_next_recharge_inr  revenue_at_risk_inr segment_name  churned
180       TP00798           0.827802                   973.554847           805.910917      Premium        1
412       TP02346           0.728875                  1012.064509           737.668816      Premium        1
368       TP02228           0.584718                  1194.095738           698.208924      Premium        1
330       TP00923           0.524680                  1298.758453           681.432509      Premium        1
344       TP00986           0.703701                   908.657380           639.422851      At-Risk        1
81        TP00061           0.684638                   866.387163           593.161680      At-Risk        1
265       TP00453           0.569806                  1037.071781           590.929447      At-Risk        1
206       TP01620           0.647568                   893.394469           578.533690      At-Risk        1
127       TP00188           0.647099                   784.090183           507.384089  Established        1
70        TP01548           0.367085                  1320.746015           484.826213      Premium        0
155       TP02317           0.432322                  1116.044798           482.490956      Premium        1
121       TP01015           0.398383                  1195.126443           476.117906      Premium        0
210       TP00834           0.653293                   726.822378           474.828116      At-Risk        1
43        TP02113           0.756926                   621.592520           470.499554  Established        1
19        TP00789           0.438227                  1069.046170           468.484798      Premium        0
```


Total expected risk INR 8,689.90; actual churners 12/15. This retrospective test-set list is illustrative, not a forward-looking evaluation.