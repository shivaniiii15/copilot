## Classification

weak: 0 valid, 0 correct (0.00%), 18 recovered rate limits.

zero_shot: 146 valid, 123 correct (84.25%), 18 recovered rate limits.

few_shot: 146 valid, 142 correct (97.26%), 18 recovered rate limits.

Wrong few-shot tickets:

```text
ticket_id                                                                                                  text true_category     few_shot
    T0041    Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan.   plan_change      billing
    T0094                                  I want to cancel my subscription because the picture keeps freezing.  cancellation       signal
    T0110              Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night.        signal cancellation
    T0136 Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help.        signal cancellation
```

Mixed intents confuse the lexical mock. Add examples contrasting primary and secondary intents, and make the intended resolution explicit. Complex ambiguous reasoning may justify extra tokens; a fixed-label classification task does not require a lengthy reasoning trace.

## Validated extraction

{'subscriber_id': None, 'category': 'billing', 'urgency': 3, 'wants_refund': False}

[(('urgency',), 'less_than_equal')]

[(('category',), 'literal_error')]

First pass valid: 118; after retry: 28; manual_review: 4.

First failures: {'invalid_json': 16, 'category': 10, 'urgency': 6}; rate limits: 23. Refund: 31; null ID: 75.

Manual-review tickets would be queued for human verification, not silently dropped.