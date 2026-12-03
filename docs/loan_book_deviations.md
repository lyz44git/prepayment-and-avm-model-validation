# Loan-book study: deviations from the analysis plan

The plan (`docs/loan_book_plan.md`) was hashed on 2026-12-01 before any quantity in the study was computed
(`reports/p4/plan_hash.json`). Each change made after that is listed here with the reason and when it was made.

## D1. Recording check: the completeness rule (made before any forecast was scored)

The plan dates the last complete month as the month before the first run of two consecutive months, from 2024-01,
whose recorded first disbursements fall below 0.97 of the number expected from approvals. Applied as written, the
rule fires at once and dates the last complete month 2023-12. It cannot separate an incomplete month from an
ordinary one: in 2022–2023, complete by any reading, the monthly ratio has a standard deviation of 0.088 and 9 of 24
months fall below 0.97 (`reports/p4/recording_check.json`). The plan did not anticipate this noise.

Replacement: the same rule on the ratio of three-month totals ending in each month, with the threshold set from the
reference period alone, at the mean minus two standard deviations of that ratio over 2022-03 to 2023-12 (0.929). A
final month below the threshold counts as a run, since no later month exists. The result is a last complete month of
2026-08; 2026-09, with 354 recorded first disbursements against about 3,800 expected, is excluded. Both rules and the
monthly table are published. The change was made after the monthly ratios were seen and before any forecast, exit or
balance was computed.

**Effect on the rules (computed after the results, 2026-12-02).** The choice decides rule P2. Under the rule as
written the 2023-12 origin has no month to score and is left out of every 24-month rule. On the seven remaining
origins P1 is 2 of 7, P2 5 of 7 and P3 4 of 7; at the 53 quarter-end origins whose 12-month windows end by
2023-12, P4's comparison gives 0.156 for V2a against 0.116 for E1 and 0.146 for N1 (p = 0.22). None of the four
rules is met under the rule as written; under D1, P2 is met with 6 of 8.
