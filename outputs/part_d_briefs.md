## Retention briefs

Valid 15/15.

Bands: {'High': 13, 'Medium': 2}.

Actions: {'Offer a free add-on pack for 2 months.': 5, 'Offer an auto-renew setup call and a 7 day grace extension.': 4, 'Offer a loyalty discount of 15 percent on the next three recharges.': 4, 'No retention offer applies; keep monitoring the account.': 2}.

| Condition | Action |
|---|---|
| High, >=3 failures | Auto-renew setup and 7-day grace |
| High, fewer failures, tenure >=12 | 15% loyalty discount on three recharges |
| High, fewer failures, tenure <12 | Free add-on 2 months |
| Medium / Low | No offer |

All valid records must cite retention_offers_policy.txt and agree with source facts and model probability. Actual eligibility also depends on offer history not present in the dataset.