# Loan-book study: exploration after the registered results (candidates fixed 2026-12-02, before any was run)

The four registered rules (docs/loan_book_plan.md) are closed: P2 passed; P1, P3 and P4 did not
(reports/p4/rules_summary.json). Nothing below replaces them. This file lists, before any candidate is fitted, what
is tried, how one candidate is chosen, and where it is checked. All candidates were written after the registered
results had been seen, so the eight registered origins are a development set here.

## What the registered results show (reports/p4)

1. **Exit dollars (P1).** By months to scheduled maturity, 93-98% of recorded payoff dollars come from loans with
   more than 36 months left. Loans within 12 months of maturity are under-forecast in counts (0.38-0.83) but hold
   0.1-0.7% of payoff dollars. The dollar miss is a level miss on long-dated loans; for loans with more than 84
   months left, forecast / recorded payoff dollars is 5.0 at 2009-12, 0.73-0.83 at 2013-2019 while counts are
   0.96-1.13, and 1.0-1.1 at 2021-2023 (reports/p4/runoff_by_maturity.csv).
2. **Charge-off exits are measured on a revised term.** For charged-off loans the estimated balance at charge-off,
   on the recorded term, sums to 0.59 of the recorded gross charge-off amount, and 42% of them are at or past the
   recorded maturity when charged off. The recorded side of the charge-off exit is therefore too small.
3. **New-loan volume (P2, P4).** V2 is below the recorded 12-month total at 91% of the 57 origins (mean ratio 0.87);
   E1 at 56% (0.98). V2 takes a seasonal difference with no constant, so it carries no growth.
4. **Charge-offs of new loans.** Forecast 8-17 times recorded with M1, 2-10 times with M1v.

## Candidates

**Payoff hazard** (charge-off hazard M1 as registered; realised macro):

| Code | Change from the registered payoff logit (B) |
|---|---|
| NM | no macro terms |
| IA | adds log amount x age-spline interactions |
| AW | same design, likelihood weighted by gross approval |
| RC | B scaled by k = recorded / expected payoff dollars over months T-11..T, capped to 0.25-4 |
| RCg | as RC with one k per processing group |
| AWRC | AW scaled as RC |

**Exit measure** (reported beside the registered one, for every candidate): charge-off exits counted in charge-off
dollars (forecast: hazard x severity x gross approval; recorded: gross charge-off amount) instead of the estimated
balance.

**Charge-off hazard, loans up to 24 months old** (book and the loans actually disbursed in T+1..T+24, recorded
volume): M1 and M1v as registered; M1a and M1va scale each by k per age band (1-24, 25-60, over 60 months) =
recorded / expected charge-off counts over months T-23..T, capped to 0.25-4 (the trailing rule of R2a in the
credit-loss study, by age band).

**Volume** (same 40 series, log1p, MinT as adopted):

| Code | Model |
|---|---|
| S0 | SARIMA(1,0,0)(0,1,1)12, no macro, no constant (V2 without its macro terms) |
| S1 | S0 with drift |
| V3a / V3b | V2 with drift, realised macro / macro held at T |
| A1 | SARIMA(0,1,1)(0,1,1)12 |
| C1 | mean of E1 and S1 |
| C2 | mean of E1 and V3b |

## Choice and check

- **Development set:** the eight registered December origins (2009..2023, odd years); for volume also the 57
  quarter-end origins at 12 months.
- **Choice:** payoff: lowest mean absolute log error of 24-month exit dollars (registered measure) over the eight
  origins. Volume: lowest 12-month US dollar mean absolute log error over the 57 origins among methods that use no
  macro value after T (V3a is reported, not eligible). Charge-off: lowest mean absolute log error of 24-month
  charge-off counts of loans up to 24 months old.
- **Check set:** December origins of even years, 2010..2022 (seven), not used in any run so far. Each chosen
  candidate is run there once, beside the registered method and its benchmark. Their 24-month windows overlap the
  development windows by 12 months, so this is a check on origins not used for the choice, not an independent sample.
- Whatever the check shows is reported. A candidate that fails the check is reported as failed.
