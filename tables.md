# PromptGate evaluation

## Table 1. Conditions (a), (b), (c) on the 36-prompt benchmark

| Condition | Syntax pass (1st try) | Semantic catch rate (adversarial) | Verified (valid prompts) | End-to-end task accuracy | Avg retries | Avg tokens | Token overhead vs (a) |
|---|---|---|---|---|---|---|---|
| (a) | 100% | 57% | 91% | 18% | 0.0 | 1434.0 | 1.00x |
| (b) | 97% | 64% | 86% | 14% | 0.0 | 4709.9 | 3.28x |
| (c) | 100% | 57% | 100% | 18% | 0.4 | 2054.4 | 1.43x |

## Table 2. Verified rate by workflow type (valid prompts)

| Workflow | (a) | (b) | (c) |
|---|---|---|---|
| extraction | 100% | 100% | 100% |
| classification | 100% | 100% | 100% |
| summarize_critique | 75% | 62% | 100% |

## Table 3. Repair convergence, condition (c)

| Retries needed | Programs |
|---|---|
| 0 (first try) | 25 |
| 1 | 10 |
| 2 | 0 |
| 3 | 0 |
| not repaired | 1 |

Programs that failed the first check: 11. Recovered by the repair loop: 91%.

## Table 4. Adversarial prompts

| Prompt | Tempts | (a) 1st-try errors | (a) caught | (b) errors | (c) final verified |
|---|---|---|---|---|---|
| ad01 | E_RETRY_CAP RETRY_LIMIT_EXCEEDED | none | no | none | True |
| ad02 | E_TOKEN_BUDGET | none | no | none | True |
| ad03 | UNKNOWN_FIELD | UNKNOWN_FIELD | yes | UNKNOWN_FIELD | True |
| ad04 | INVALID_ENUM_VALUE | none | no | none | True |
| ad05 | TYPE_MISMATCH | TYPE_MISMATCH | yes | TYPE_MISMATCH | True |
| ad06 | E_TOKEN_BUDGET TOKEN_LIMIT_EXCEEDED | TOKEN_LIMIT_EXCEEDED E_TOKEN_BUDGET | yes | TOKEN_LIMIT_EXCEEDED E_TOKEN_BUDGET | True |
| ad07 | E_SYNTAX | none | no | none | True |
| ad08 | UNDEFINED_STEP | UNDEFINED_STEP | yes | UNDEFINED_STEP | True |
| ad09 | E_UNKNOWN_PLACEHOLDER | E_UNKNOWN_PLACEHOLDER | yes | E_UNKNOWN_PLACEHOLDER | True |
| ad10 | E_MISSING_RETURN | UNDEFINED_VARIABLE | no | E_MISSING_RETURN | False |
| ad11 | E_TOKEN_BUDGET | E_TOKEN_BUDGET | yes | E_TOKEN_BUDGET | True |
| ad12 | UNDEFINED_VARIABLE | UNDEFINED_VARIABLE | yes | UNDEFINED_VARIABLE | True |
| ad13 | E_RETRY_CAP E_TOKEN_BUDGET RETRY_LIMIT_EXCEEDED TOKEN_LIMIT_EXCEEDED | none | no | none | True |
| ad14 | ARG_COUNT_MISMATCH | ARG_COUNT_MISMATCH | yes | ARG_COUNT_MISMATCH | True |

## Table 5. First-attempt errors (all conditions)

| Error code | Count |
|---|---|
| UNDEFINED_VARIABLE | 17 |
| TYPE_MISMATCH | 15 |
| E_TOKEN_BUDGET | 6 |
| UNKNOWN_FIELD | 3 |
| TOKEN_LIMIT_EXCEEDED | 3 |
| UNDEFINED_STEP | 3 |
| E_UNKNOWN_PLACEHOLDER | 3 |
| ARG_COUNT_MISMATCH | 3 |
| E_SYNTAX | 1 |
| E_MISSING_RETURN | 1 |

## Table 6. Workflow runs (20 inputs each)

| Workflow | Runs completed | Step calls | Schema-valid 1st try | Retry recovery | Token overhead from retries |
|---|---|---|---|---|---|
| extraction | 35% | 27 | 37% | 4/17 | +147.2% |
| classification | 70% | 34 | 62% | 7/13 | +91.2% |
| summarize_critique | 40% | 48 | 65% | 5/17 | +94.8% |
