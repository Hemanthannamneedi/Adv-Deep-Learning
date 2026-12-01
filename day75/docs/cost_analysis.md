# Cost Analysis

## Objective

Estimate API usage and potential costs for 1,000 daily users.

## Cost formula

Input cost:

`Input tokens × Input price per million / 1,000,000`

Output cost:

`Output tokens × Output price per million / 1,000,000`

Total cost:

`Input cost + Output cost`

## Example planning scenario

The following values are hypothetical planning assumptions, not measured usage or current API prices.

| Metric                    | Assumption |
| ------------------------- | ---------: |
| Daily users               |      1,000 |
| Requests per user per day |          2 |
| Average input tokens      |        500 |
| Average output tokens     |        200 |
| Daily requests            |      2,000 |
| Daily input tokens        |  1,000,000 |
| Daily output tokens       |    400,000 |

If the current model's input price is `P_in` and output price is `P_out`, both per million tokens:

`Daily cost = (1 × P_in) + (0.4 × P_out)`

`Monthly cost (30 days) = 30 × daily cost`

## Cost optimization

1. Limit unnecessary conversation history.
2. Use concise prompt templates.
3. Set reasonable output token limits.
4. Choose an appropriate model for each task.
5. Monitor token usage regularly.
6. Cache repeated requests where appropriate.

Actual cost depends on the selected model, current provider pricing, token usage, and any applicable discounts.
