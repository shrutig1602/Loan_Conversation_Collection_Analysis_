# Detection Approach Comparison Report

## Classification metrics (accuracy / precision / recall / F1)

| task               | approach   |   n |   accuracy |   precision |   recall |    f1 |   tp |   fp |   tn |   fn |   line_match_rate |
|:-------------------|:-----------|----:|-----------:|------------:|---------:|------:|-----:|-----:|-----:|-----:|------------------:|
| compliance         | llm        |   7 |      1     |       1     |        1 | 1     |    3 |    0 |    4 |    0 |             1     |
| compliance         | ml         |   7 |      0.571 |       0.5   |        1 | 0.667 |    3 |    3 |    1 |    0 |             0.571 |
| compliance         | rule_based |   7 |      0.429 |       0.429 |        1 | 0.6   |    3 |    4 |    0 |    0 |             1     |
| profanity_agent    | llm        |   7 |      1     |       1     |        1 | 1     |    2 |    0 |    5 |    0 |           nan     |
| profanity_customer | llm        |   7 |      1     |       1     |        1 | 1     |    1 |    0 |    6 |    0 |           nan     |
| profanity_agent    | ml         |   7 |      1     |       1     |        1 | 1     |    2 |    0 |    5 |    0 |           nan     |
| profanity_customer | ml         |   7 |      1     |       1     |        1 | 1     |    1 |    0 |    6 |    0 |           nan     |
| profanity_agent    | rule_based |   7 |      1     |       1     |        1 | 1     |    2 |    0 |    5 |    0 |           nan     |
| profanity_customer | rule_based |   7 |      1     |       1     |        1 | 1     |    1 |    0 |    6 |    0 |           nan     |


**Confusion matrix legend:** tp = correctly flagged, fp = false alarm, tn = correctly cleared, fn = missed violation.
