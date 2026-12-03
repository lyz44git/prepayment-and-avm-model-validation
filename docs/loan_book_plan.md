# Small-business loan book: balance runoff and new-loan volume — analysis plan

Written on 2026-12-01, before any quantity in this study was computed. The SHA-256 of this file is recorded by the
first script before it reads an outcome (`reports/p4/plan_hash.json`), and every later script refuses to run if the
text has changed. Changes after that are logged as deviations in the report.

**Known when this plan was written.** From the credit-loss study: monthly counts of payoffs and charge-offs
(`reports/p3/monthly_actuals.csv`); the payoff hazard fitted on 2006–2019 predicts about 1.1 payoffs per recorded
payoff in 2020-01 to 2026-09; the 24-month charge-off backtests at eight origins (`r4_backtest_rolling_v2.csv`);
loan counts by approval fiscal year (`business_age_by_approval_fy.csv`); and 354 loans in the book first disbursed in
2026-09, far fewer than a usual month. SBA also publishes annual 7(a) totals. Profiled for this plan, structure
only: the approval-to-disbursement lag (median 1 month, 95th percentile 6, 99th percentile 15); the share of loans
with no recorded interest rate (all loans approved FY2000–FY2008, 2% of FY2009–FY2013, none later); and counts by
processing group and census division for disbursement months 2001-01 to 2009-12, which precede every forecast window.
**Not computed before this plan:** remaining balances or exit dollars at any origin, any monthly series of new loans
after 2009-12, and any forecast of volume.

## Purpose

A loss in dollars is a loss rate times a balance. The credit-loss study validates the rate. This study asks how well
the balance can be forecast: how fast the loans on the book leave it, how much new lending arrives, and what the two
add up to under the Federal Reserve's scenarios.

1. **Runoff.** For the loans on the book at an origin T, how close are forecast exits to recorded exits 12 and 24
   months later?
2. **New volume.** Can monthly new lending, by processing group and census division, be forecast 12 to 24 months
   ahead better than seasonal benchmarks, and does knowing the macro path help?
3. **Book.** Do runoff and new volume together give the balance 24 months ahead within a set tolerance? How much do
   loans not yet on the book add to balances and to charge-off dollars over that horizon?
4. **Projection.** Balance and charge-off dollars for 2026-10 to 2028-12 under the Fed 2026 baseline and severely
   adverse scenarios.

## Data and population

The SBA 7(a) FOIA files as of 2026-09-30 and the Federal Reserve 2026 scenario files, as in the credit-loss study.
No new data. Population, loan table, hold-out states, hazards and severity are those of the credit-loss study; the
loan table is the one behind the published credit-loss tables, and the first script checks that the book at each
origin and its 24-month charge-off forecast reproduce `r4_backtest_rolling_v2.csv` before anything new is read.

## Definitions

- **Estimated balance.** Gross approval times the share outstanding on a level-payment schedule at the loan's age,
  zero from scheduled maturity. Where no rate is recorded, the median recorded rate among loans on the book at T is
  used. The files carry no balances (finding L8), so forecast and recorded sides use the same schedule: the tests
  concern exits and inflow, not amortisation. Sensitivity: the assumed rate moved by ±2 points.
- **Exit.** The month of payoff or of charge-off. Exit dollars are the estimated balance at the start of the exit
  month, after the previous month's scheduled payment, so that balance at T = scheduled amortisation + exits +
  balance at T+h holds exactly for the book.
- **Book at T.** As in the credit-loss backtest: loans disbursed before month T and still open after T. Loans first
  disbursed in month T are known at T but enter the risk set only at T+1; they are run off with the book in Part 3.
- **New loans.** Loans first disbursed in months T+1 to T+24 (the horizons of the volume forecasts), counted and summed
  (gross approval) by first-disbursement month. Kept if open for at least one month and disbursed no more than 12
  months before approval.
- **Volume series.** 2001-01 onward. The files start with loans approved in FY2000, so months in 2000 are incomplete.
- **Segments.** Three processing groups (Express; Preferred Lenders; Standard and other, which includes Low
  Documentation until that programme ended in 2005) by nine census divisions: 27 cells, 12 margins and the US total,
  40 series for each of two measures (count and dollars).

## Recording check, run before any forecast is scored

Recent disbursement months are incomplete in a file dated 2026-09-30. Each month from 2024-01 gets a completeness
ratio: recorded first disbursements divided by the number expected from approvals by month (all approved loans not
cancelled, read from the raw files) and the approval-to-disbursement lag distribution of loans approved in 2015–2019.
The last complete month is the month before the first run of two consecutive months below 0.97. Scoring and the fit
of the projection stop there. If it falls before 2025-12, the 2023-12 origin is scored on the months available, is
flagged, and counts toward a 24-month rule only with at least 18 months. The ratio overstates incompleteness slightly,
since some approved loans are cancelled later; the table is published whatever it shows.

## Part 1. Runoff of the book

- Origins: December of 2009, 2011, 2013, 2015, 2017, 2019, 2021 and 2023; horizons 12 and 24 months. The eight
  24-month windows do not overlap.
- Models, refitted on months up to T exactly as in the credit-loss backtest: M1 (payoff and charge-off logits),
  M1v (approval-era effects in the charge-off logit) and M0 (lookup), with the realised macro path and with macro
  held at its value at T. No relief overlay.
- Benchmark R0, a run rate: the share of the estimated balance at T−24 that exited over the following 24 months,
  applied to the balance at T (for 12 months, the share of the balance at T−12 that exited over 12 months).
- Reported at each origin: forecast ÷ recorded exit dollars, split into payoff and charge-off; remaining loans and
  remaining estimated balance at T+12 and T+24; the same for the nine hold-out states.

## Part 2. New-loan volume

- Fit window: 2001-01 to T, on log(1 + monthly value), for each of the 40 series and both measures.
- Methods:
  - N1, seasonal naive: the same month a year earlier.
  - N2, flat: the mean of the last 12 months.
  - E1, exponential smoothing: `statsforecast` AutoETS with a 12-month season.
  - V2, regression with seasonal ARIMA errors: order (1,0,0)(0,1,1)12, no constant, with the four macro terms of the
    credit-loss study (4-quarter change in unemployment, BBB spread, prime rate and its 4-quarter change; quarterly
    values applied to each month, lag 0), run with (a) the realised macro path and (b) macro held at T. No lag or
    order is selected. A series that fails to converge is refitted without the AR term and logged.
- Adding up: forecasts are returned to levels as exp(f) − 1, without a bias adjustment, and reconciled. Bottom-up is
  the default. MinT-shrink, with each method's in-sample one-step errors in levels over the 60 months to T, replaces
  it for every method only if, for V2 (a), it lowers the mean absolute log error of 12-month dollar totals on the
  dense origins both for the US and on average over the three processing groups. The rules below use the
  reconciliation adopted here.
- Origins: the eight December origins (24 months), and for comparing methods only, 57 quarter-end origins from
  2009-12 to 2023-12 (12-month totals).
- Scores: forecast ÷ recorded totals; absolute log ratio; RMSSE by level; Diebold–Mariano tests with the
  Harvey–Leybourne–Newbold correction and a Bartlett kernel whose bandwidth equals the number of overlapping origins.
- Programme events (fee relief and higher guarantees in 2009–2011 and 2021, the Paycheck Protection Program in
  2020–2021, federal shutdowns) are compiled with sources before scoring and used only to read the errors. No
  forecast uses them.

## Part 3. The book 24 months ahead

- Balance at T+24 = remaining balance of the book at T and of the loans disbursed in month T + balance of new loans.
  New loans are represented by the loans disbursed in the same cell in months T−11 to T (a cell with fewer than 30
  uses its processing group's loans), with weights scaled to the forecast dollars of each month, entering at age 0
  and run through the hazards fitted at T.
- Reported: forecast ÷ recorded estimated balance at T+12 and T+24, by processing group; the share of the T+24
  balance and of 24-month charge-off dollars that comes from new loans, forecast and recorded.
- Stock-flow check on recorded data: balance at T, less scheduled amortisation, less exits, plus the balance of new
  loans, must equal the balance at T+24 to rounding.

## Pass rules, fixed here

| | Quantity (24 months, realised macro) | Rule |
|---|---|---|
| P1 | Exit dollars of the book at T, M1 | forecast ÷ recorded within 0.85–1.15 at 6 or more of the 8 origins |
| P2 | US new-loan dollars, V2 reconciled | within 0.75–1.25 at 6 or more of 8 |
| P3 | Estimated balance at T+24, M1 with V2 | within 0.90–1.10 at 6 or more of 8 |
| P4 | 12-month US new-loan dollars on the 57 origins | V2 (a) "earns its macro terms" if its mean absolute log error is below both N1 and E1 and the two-sided Diebold–Mariano test against the better of the two has p < 0.05 |

0.75–1.25 is the band of the 24-month loss backtest. Exits are far more frequent than charge-offs, so their band is
narrower; the balance band follows from the two. The run-rate benchmark R0 and the results with macro held at T are
reported beside each rule. Counts, segments and 12-month horizons are reported without a rule. A rule that fails is
recorded as a finding with its use limit, as in the other studies.

## Part 4. Projection, 2026-10 to 2028-12

- Book: the 232,292 loans of the credit-loss study's lifetime estimate. Hazards and severity: its final fits, M1 and
  M1v; new loans take the latest approval-era effect.
- Scenarios: Fed 2026 baseline and severely adverse, with the paths used in the credit-loss study.
- New volume: V2 under each scenario if P2 and P4 are met. Otherwise the benchmark with the lower error is used for
  both scenarios, and V2's scenario difference is shown as a labelled sensitivity. For months after the last complete
  month and up to 2026-09, only the forecast in excess of recorded disbursements is added.
- Reported by month and processing group: estimated balance, new volume, exits, charge-off dollars and the lender's
  share; the scenario difference; and the share of the 2028-12 balance and of nine-quarter charge-off dollars that
  comes from loans not yet on the book. The scenarios are hypothetical paths, not forecasts.

## Not covered

Revolving lines, recorded balances, draws, delinquency and recoveries are not in the data. Volume is modelled for the
programme as a whole, not for a lender. Macro inputs are today's revised values, not the values known at each origin.

## Publication

Aggregate tables only, none above 2,000 rows, no borrower or lender names. One script runs the study end to end from
the public files; tests on simulated data check that reconciled forecasts add up, that no forecast uses a later month,
and the balance arithmetic.
