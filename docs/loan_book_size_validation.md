# Small-business loan book: runoff, new-loan volume and the balance 24 months ahead

Public SBA 7(a) loan data, as of 2026-09-30. Study dated December 2026. The analysis plan was written and hashed on
2026-12-01, before any quantity in this study was computed (`docs/loan_book_plan.md`; hash in
`reports/p4/plan_hash.json`). The plan, its hash and the results are published together, so the hash shows that the plan has
not changed since the first run; it cannot show a reader that the plan came first. One change was made afterwards and is listed with its reason in
`docs/loan_book_deviations.md` (deviation D1). Work done after the registered results is kept apart in §7 and replaces none of
them. Files cited by name alone are in `reports/p4/` in §1 to §6 and in `reports/p4x/` in §7.

## 1. Purpose and summary

A loss in dollars is a loss rate times a balance. The credit-loss study (`docs/credit_loss_cecl_validation.md`)
validates the rate. This study asks how well the balance can be forecast 24 months ahead: how fast the loans on the
book leave it (runoff), how much new lending arrives (new volume), what the two add up to (the book), and what they
imply for 2026-10 to 2028-12 under the Federal Reserve's 2026 scenarios (projection). The hazards and the severity
model are those of the credit-loss study, refitted at each origin exactly as in its backtest and not changed here.

**In short.** As first specified, the forecast of the balance was within 10% of recorded at 4 of the 8 registered
origins, and at 19 of the 29 half-yearly origins scored in all. The miss was in new lending: with recorded
lending the count is 28 of 29. The combination this study recommends takes runoff from the credit-loss hazards and
new lending from the mean of exponential smoothing and a seasonal ARIMA with drift (C1). It is within 10% at 25 of
29 origins, the same as the book balance extended along its own two-year trend, 5% low on average, and at 0.944 of
recorded at an origin scored after it was chosen (§7.6, §7.7). Its forecast for 2028-12, frozen on 2026-12-02 to be
scored against later SBA files, is $139.1bn; the 10% and 90% points of its past errors put the balance between
$134bn and $161bn. What the study supports using is in §9.

Four rules were fixed in the plan. One was met (`reports/p4/rules_summary.json`), and only under deviation D1: under
the plan's completeness rule as written, the 2023-12 origin cannot be scored and none of the four is met (§2).

| Rule | Quantity (realised macro path) | Rule | Result | Met |
|---|---|---|---|---|
| P1 | Exit dollars of the book at T over 24 months, M1 | forecast ÷ recorded within 0.85–1.15 at 6 or more of 8 origins | 2 of 8 | No |
| P2 | US new-loan dollars over 24 months, V2a reconciled | within 0.75–1.25 at 6 or more of 8 | 6 of 8 | Yes |
| P3 | Estimated balance at T+24, M1 with V2a | within 0.90–1.10 at 6 or more of 8 | 4 of 8 | No |
| P4 | 12-month US new-loan dollars at 57 origins | V2a's mean absolute log error below N1 and E1, and a two-sided Diebold–Mariano test against the better of the two with p < 0.05 | 0.158 against 0.115 (E1) and 0.142 (N1); p = 0.15 | No |

Forecast ÷ recorded is the same level check as predicted ÷ actual in the credit-loss report: 1 is a perfect forecast.
The ratios at each origin are in §3 (P1), §4 (P2) and §5 (P3), and are drawn in Figures 10 and 11 of the README. What the
registered results show:

- **The balance was missed mainly through new-loan volume.** New loans are 38% to 45% of the balance at T+24 and the
  volume forecast was up to 31% low, so the volume error times the new-loan share accounts for most of the balance
  error (`book.csv`). Three of the four P3 misses (2015, 2019 and 2023) are inside the band with recorded volume. The
  fourth, 2009-12, is a runoff miss and stays outside (0.82).
- **Simple history did as well or better.** The book balance at T plus its change over the previous 24 months is
  within 10% of the balance at T+24 at 7 of 7 origins that have a previous one (error 0.068), against 4 of 7 (0.092)
  for the registered combination. Carrying forward the last window's recorded charge-offs of new loans is closer
  than the hazards' forecast of them at 7 of 7 (§5). Over all 29 origins the trend is inside the band at 25 (§7.6).
- **The balance says little about the runoff model.** The remaining balance of the book at T+24 is within 10% of
  recorded at 7 of 8 origins, but exits are only 14% to 40% of that balance, so an exit forecast 25% off moves it by
  less than 10%. A run rate in place of the hazards gives 8 of 8 when given the recorded amortisation, and the share
  of the book still outstanding over the previous 24 months gives 7 of 7 from history alone, as M1 does (§3). The
  runoff model is judged on exit dollars.
- **The volume rule was met from below.** All eight 24-month volume forecasts are under recorded, seven of them by more
  than 10%. Exponential smoothing (E1) is inside the volume band at 8 of 8 origins. The shortfall is in the size of
  loans, not their number: V2a's 24-month count forecasts average 1.04 of recorded and the implied average loan
  size 0.81 (§4).
- **The macro terms did not earn their place.** At 12 months V2a has a larger error than E1 and N1, and holding the
  macro path at its value at T gives the same error (0.158).
- **Exit dollars were missed in level.** M1 is within 15% at 2 of 8 origins, the same count as a run rate (R0), with
  a larger mean absolute log error (0.288 against 0.230).

Four further rounds were specified and run after these results (§7). They trace the volume shortfall to a model
whose level lagged recent lending, and put the registered hazards with a volume forecast that follows recent lending
level with a trend in the balance (25 of 29 origins each). For that combination they give the accuracy by
processing group, the bias, an interval from its past errors, the result at an origin scored afterwards, the range
of new lending recorded going into two downturns, and the hazard to use for loss dollars. Exit dollars and the
charge-offs of young loans stay open.


### Codes used in this report

| Code | Meaning |
|---|---|
| T | Forecast origin, the last month of data used; windows run from T+1 |
| M0, M1, M1v | The credit-loss study's lookup, logit champion, and logit with approval-era effects in the charge-off hazard |
| B | The payoff logit of M1 and M1v, as registered |
| R0 | Run-rate benchmark: the share of the balance at T−24 that exited over the next 24 months, applied to the balance at T |
| N1, N2 | Seasonal naive (the same month a year earlier); flat (the mean of the last 12 months, taken on the log(1 + value) scale like every method and returned to levels) |
| E1 | Exponential smoothing: `statsforecast` AutoETS with a 12-month season |
| V2a, V2b | Regression with seasonal ARIMA errors (1,0,0)(0,1,1)12, no constant, on the four macro terms of the credit-loss study; (a) realised macro path, (b) macro held at T |
| BU, MinT | Bottom-up reconciliation; minimum-trace reconciliation with a shrunk error covariance |
| P1–P4, D1 | The four registered rules (not the folder names `reports/p1` to `reports/p4`, which number the studies); the one deviation from the plan |
| S0, S1, A1 | §7 only. V2 without its macro terms; S0 with a drift; seasonal ARIMA (0,1,1)(0,1,1)12 |
| V3a, V3b | §7 only. V2 with a drift: realised macro path, macro held at T |
| C1, C2 | §7 only. Mean of E1 and S1; mean of E1 and V3b |
| NM, IA, AW | §7 only, payoff logit: no macro terms; log amount × age-spline interactions; likelihood weighted by gross approval |
| RC, RCg, AWRC | §7 only. B scaled by k = recorded ÷ expected payoff dollars over months T−11 to T, capped to 0.25–4; one k per processing group; AW scaled the same way |
| ER, CR, CRA | §7 only, payoff logit: approval-era effects; the 4-quarter log change of the commercial real estate price index; that term and its interaction with log amount |
| RCh, CRAh | §7 only. B, and CRA, scaled by the square root of the trailing factor (a half-strength factor) |
| K0, K1, K2 | §7.6 only. The registered E1 count forecasts times the average loan size of the processing group over the last 12 months: held; growing at its rate over the last 24 months; growing at its rate since 2001 |
| M1a, M1va, M1vi | §7 only, charge-off hazard: M1 and M1v scaled by a trailing 24-month factor per loan-age band; M1v with log amount × age-spline interactions |

## 2. Data and definitions

The SBA 7(a) FOIA files as of 2026-09-30 and the Federal Reserve 2026 scenario files, as in the credit-loss study.
No new data. Population, loan table, hold-out states, hazards and severity are those of the credit-loss study. Before
anything new is read, the first runoff script checks that the book at each origin and its 24-month charge-off
forecast reproduce the credit-loss backtest (`reports/p3/r4_backtest_rolling_v2.csv`); the largest relative
difference is 2 × 10⁻¹³ (`runoff_checks.csv`).

- **Book at T.** Loans disbursed before month T and still open after T, as in the credit-loss backtest: 199,027 to
  214,170 loans, with an estimated balance of $40.6bn at 2009-12 and $109.2bn at 2023-12 (`runoff.csv`). Loans first
  disbursed in month T are known at T, enter the risk set at T+1, and are run off with the book in Part 3.
- **Estimated balance.** Gross approval times the share outstanding on a level-payment schedule at the loan's age,
  zero from scheduled maturity. Between 4% and 11% of the loans on the book at T are past their recorded maturity and
  carry a balance of zero (`runoff_by_maturity.csv`). The term is the one in the 2026-09 file: where it was revised
  after T (credit-loss finding L1), the balance at T reflects that revision, on both sides. The files carry no balances (credit-loss finding L8), so the forecast and the recorded
  side use the same schedule: the tests concern exits and inflow, not amortisation. Where no rate is recorded, the
  median recorded rate among loans on the book at T is used (5.99% to 6.25%). Moving it by ±2 points changes the
  24-month exit ratio by 0.011 or less for M1 (0.012 for M1v) and the remaining-balance ratio by 0.003 or less (`runoff.csv`, `rate_fill`).
- **Exit dollars.** A loan exits in the month of payoff or of charge-off. Exit dollars are the estimated balance at
  the start of the exit month, so that balance at T = scheduled amortisation + exits + balance at T+h holds exactly
  for the book. It holds to rounding on recorded data (`runoff.csv`, `stock_flow_gap`; `book_checks.csv`).
- **New loans.** Loans first disbursed in months T+1 to T+24, counted and summed (gross approval) by
  first-disbursement month; kept if open for at least one month and disbursed no more than 12 months before approval.
- **Volume series.** 2001-01 to 2026-09, 309 months. Three processing groups (Express; Preferred Lenders; Standard and
  other) by nine census divisions give 27 cells, 12 margins and the US total: 40 series for each of two measures,
  count and dollars (`volume_monthly.csv`). Summed by calendar year from that file, US new-loan dollars were $7.8bn in
  2009, $30.1bn in 2021 and $27.3bn in 2025.
- **Origins.** Runoff and the balance: December of 2009, 2011, 2013, 2015, 2017, 2019, 2021 and 2023, whose 24-month
  windows do not overlap. Volume: the same eight at 24 months and, for comparing methods only, 57 quarter-end origins
  from 2009-12 to 2023-12 at 12 months, whose windows overlap. The realised macro path uses today's revised values,
  not the values known at each origin. The volume series at each origin are the history as recorded in the 2026-09
  file; a forecaster at T would have seen the latest months incomplete (the recording check below finds this material
  in 2026), and the back-tests do not simulate that.

**Recording check and deviation D1.** Recent disbursement months are incomplete in a file dated 2026-09-30. Each month
gets a completeness ratio: recorded first disbursements over the number expected from approvals and the
approval-to-disbursement lag of loans approved in 2015–2019 (`recording_check.csv`). The plan dated the last complete
month as the month before the first run of two consecutive months, from 2024-01, with a ratio below 0.97. Applied as
written, the rule fires at once and gives 2023-12: in 2022–2023 the monthly ratio has a standard deviation of 0.088
and 9 of 24 months fall below 0.97, so it cannot tell an incomplete month from an ordinary one
(`recording_check.json`). D1 applies the same rule to the ratio of three-month totals, with the threshold set from
2022-03 to 2023-12 alone at the mean minus two standard deviations (0.929); a final month below it counts as a run.
The last complete month is then 2026-08; 2026-09, with 354 recorded first disbursements against about 3,800
expected, is excluded. The change was made after the monthly ratios were seen and before any forecast, exit or
balance was computed. The choice decides one rule. Under the rule as written the last complete month is 2023-12,
so the 2023-12 origin has no month to score, and the plan's provision for a short window (scored on the months
available, counted only with at least 18) leaves it out. On the seven remaining origins P1 is 2 of 7, P2 5 of 7
and P3 4 of 7; at the 53 quarter-end origins whose 12-month windows end by 2023-12, V2a's error is 0.156 against
0.116 (E1) and 0.146 (N1), p = 0.22. None of the four rules is met. Under D1, P2 is met with 6 of 8. The volume
script stops if a window runs past the last complete month (Reproduce, step 4), so the plan's short-window scoring
was never implemented; the counts under the rule as written are the published ratios without the 2023-12 origin.

**Programme events.** Fee relief and higher guarantees in 2009–2011 and 2021, the Paycheck Protection Program, and
three lapses in appropriations were compiled with sources before any volume forecast was scored
(`docs/loan_book_programme_events.md`). They are used only to read errors. No forecast uses them.

## 3. Part 1. Runoff of the book

At each origin the models are refitted on months up to T and each loan is projected month by month for 24 months with
both hazards, carrying its estimated balance. No relief overlay is applied. Forecast ÷ recorded exit dollars over 24
months (`runoff.csv`; `rate_fill` = median, all states):

| Origin | Book (loans) | Balance at T | Recorded exits | of which payoff | M1 | M1 payoff | M1 charge-off | M1, macro held at T | M1v | M0 | R0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2009-12 | 214,170 | $40.6bn | $4.2bn | $2.8bn | 3.29 | 4.19 | 1.54 | 2.08 | 3.28 | 2.71 | 1.48 |
| 2011-12 | 208,575 | $50.7bn | $7.1bn | $6.5bn | 1.21 | 1.02 | 3.05 | 1.22 | 1.17 | 1.65 | 0.73 |
| 2013-12 | 199,027 | $59.0bn | $12.0bn | $10.4bn | 0.84 | 0.82 | 1.02 | 0.84 | 0.79 | 1.09 | 0.69 |
| 2015-12 | 199,741 | $70.1bn | $15.4bn | $14.1bn | 0.83 | 0.74 | 1.87 | 0.81 | 0.77 | 1.02 | 0.93 |
| 2017-12 | 208,307 | $84.4bn | $20.3bn | $19.5bn | 0.89 | 0.78 | 3.82 | 0.86 | 0.82 | 0.94 | 0.92 |
| 2019-12 | 208,585 | $91.0bn | $18.3bn | $17.8bn | 1.16 | 0.80 | 13.45 | 1.05 | 0.91 | 1.18 | 1.19 |
| 2021-12 | 205,266 | $105.4bn | $26.4bn | $25.8bn | 1.11 | 1.04 | 3.83 | 0.80 | 1.07 | 0.91 | 0.80 |
| 2023-12 | 200,627 | $109.2bn | $22.3bn | $21.6bn | 1.23 | 1.14 | 3.96 | 1.30 | 1.17 | 1.19 | 1.23 |
| Within 0.85–1.15 | | | | | 2 of 8 | | | 2 of 8 | 2 of 8 | 4 of 8 | 2 of 8 |
| Mean absolute log error | | | | | 0.288 | | | 0.251 | 0.293 | 0.262 | 0.230 |

- **Rule P1 is not met.** M1 with the realised macro path is inside the band at 2017-12 and 2021-12 only; 2013-12
  (0.8442) and 2019-12 (1.1638) are just outside. The run rate R0 has the same count and a smaller error. The lookup
  M0 is inside at four origins.
- **Knowing the macro path does not help.** With macro held at its value at T the error is smaller (0.251 against
  0.288), mostly because of 2009-12 (2.08 against 3.29). At that origin the hazards forecast 4.19 times the recorded
  payoff dollars, and every hazard model is above 2; the run rate is at 1.48. For payoff dollars alone the error is
  0.325 with the realised path and 0.281 with macro held at T (4.19 against 2.16 at 2009-12).
- **Payoff carries the exit dollars**: 66% of recorded exit dollars at 2009-12 and 87% to 98% at the later origins.
  From 2013-12 to 2019-12 the payoff forecast is 0.74 to 0.82 of recorded.
- **Charge-off exits are over-forecast at every origin** (1.02 to 13.45). Two things combine: the charge-off
  over-prediction documented in the credit-loss study, and estimated balances at charge-off that the schedule
  understates (§7.1, finding LB5). In the total the two errors offset: at 2019-12 payoff dollars are $3.55bn under
  and charge-off exits $6.55bn over, a net $3.00bn over.
- **Hold-out states and 12 months.** In the nine states no model saw, M1 is inside the exit band at 4 of 8 origins
  and its remaining balance is within 10% at 7 of 8 (`scope` = hold-out states). At 12 months M1 is inside the exit
  band at 2 of 8 (mean absolute log error 0.312) and R0 at 4 of 8 (0.141).

**Remaining balance.** The remaining balance of the book at T+24 is within 10% of recorded at 7 of 8 origins for M1
(mean absolute log error 0.085; the ratios are in the table of §5), for M1 with macro held at T and for M1v, and at 6
of 8 for M0. The miss is 2009-12 (0.70). No rule was set on the remaining balance; it is reported as the plan lists
it.

**This is a loose test of the hazards.** Over 24 months the book loses 10% to 25% of its balance to exits and 12% to
18% to scheduled amortisation (`act_exit`, `act_amortisation` over `book_balance`), and the amortisation is the same
on both sides by construction. Recorded exits are 14% to 40% of the recorded remaining balance, so an exit forecast
that is 20% off moves the remaining balance by 3% to 8%, and one that is 25% off by less than 10%: the ±10% band on
the balance is much wider than the ±15% band on exits. The run rate R0 shows it. Put into the same identity (balance
at T, less recorded amortisation, less R0's exits), it gives a remaining balance within 10% at 8 of 8 origins with a
mean absolute log error of 0.060, against 7 of 8 and 0.085 for M1 (computed from `runoff.csv`; the identity
reproduces M1's own ratio to within 0.01, and to 0.03 at 2009-12). That comparison gives R0 the recorded
amortisation, which depends on when loans actually left. From history alone, the share of the book at T−24 still
outstanding at T (as an estimated balance), applied to the balance at T, is within 10% at 7 of 7 origins from
2011-12 (error 0.042), against 7 of 7 and 0.047 for M1 at the same origins. The remaining balance is therefore no evidence for
the hazard models over a run rate. The evidence on runoff is the exit-dollar test above.

**Where the payoff dollars are (diagnostic, not in the plan).** After P1 was scored, forecast and recorded payoffs of
M1 were split by the loan's months to scheduled maturity at T (`runoff_by_maturity.csv`, written by
`scripts/61b_p4_runoff_diagnostic.py`; descriptive only). Loans with more than 36 months left hold 93% to 98% of
recorded payoff dollars across the eight origins, and those with more than 84 months 63% to 87%. Loans within 12
months of maturity are under-forecast in counts (0.38 to 0.83), since the payoff hazard has no term-based feature
(the recorded term is not used as a predictor, credit-loss finding L1), but they hold 0.1% to 0.7% of the dollars.
The dollar miss is a level miss on long-dated loans. For loans with more than 84 months left, forecast ÷ recorded
payoff dollars is 5.04 at 2009-12, 0.73 to 0.83 at the 2013 to 2019 origins while counts are 0.96 to 1.13, and 1.02
and 1.12 at 2021 and 2023. In 2013–2019 the number of payoffs among long-dated loans was about right and the dollars
were low, so the loans that paid off carried larger balances than the forecast put weight on.


## 4. Part 2. New-loan volume

Each of the 40 series is modelled on log(1 + monthly value) over 2001-01 to T, for counts and for dollars, by the
five registered methods of the codes table (N1, N2, E1, V2a, V2b). Forecasts are returned to levels as exp(f) − 1,
without a bias adjustment. V2's regressors are the 4-quarter change in unemployment, the BBB spread, the prime rate
and its 4-quarter change, quarterly values applied to each month. Only V2a uses a macro value dated after T. No lag
or order is selected. A V2 fit that does not converge is refitted without the AR term: 17 of 4,560 fits, and all
converged (`volume_fit_summary.csv`; the scripts' own log has one row per fit and is not among the published tables).

**Reconciliation.** Forecasts of the 40 series do not add up, so they are reconciled. Bottom-up was the default.
The plan let MinT-shrink (each method's in-sample one-step errors in levels over the 60 months to T) replace it for
every method only if, for V2a, it lowered the mean absolute log error of 12-month dollar totals both for the US and on
average over the three processing groups. It did: 0.158 against 0.167 for the US and 0.152 against 0.167 for the
processing groups (`volume_rules.json`). MinT is used in every result below; the median shrinkage intensity is 0.17
(range 0.05 to 0.64). The unreconciled US forecast of V2a has a lower error than either reconciled one (0.147,
`volume_scores.csv`, `recon` = base), still above E1.

**24 months, eight origins.** US new-loan dollars, forecast ÷ recorded (`volume_dec_origins.csv`):

| Origin | Recorded, 24 months | V2a | V2b | E1 | N1 | N2 |
|---|---|---|---|---|---|---|
| 2009-12 | $23.8bn | 0.90 | 0.77 | 0.84 | 0.65 | 0.62 |
| 2011-12 | $26.1bn | 0.89 | 0.87 | 0.92 | 1.03 | 1.01 |
| 2013-12 | $34.9bn | 0.74 | 0.73 | 0.85 | 0.80 | 0.78 |
| 2015-12 | $42.4bn | 0.69 | 0.70 | 0.90 | 0.87 | 0.86 |
| 2017-12 | $40.3bn | 0.88 | 0.94 | 1.10 | 1.09 | 1.08 |
| 2019-12 | $48.2bn | 0.78 | 0.72 | 0.82 | 0.80 | 0.78 |
| 2021-12 | $45.8bn | 1.00 | 1.13 | 1.24 | 1.31 | 1.23 |
| 2023-12 | $53.0bn | 0.77 | 0.78 | 0.84 | 0.82 | 0.81 |
| Within 0.75–1.25 | | 6 of 8 | 5 of 8 | 8 of 8 | 6 of 8 | 7 of 8 |
| Mean absolute log error | | 0.192 | 0.228 | 0.151 | 0.199 | 0.204 |

- **Rule P2 is met**, 6 of 8. The two misses are 2013-12 (0.7385) and 2015-12 (0.6923), both from below. All eight
  forecasts are below recorded, by 17% on average. With a band of ±20% instead of ±25% (a sensitivity, not a rule)
  V2a would be inside at 4 of 8 and E1 at 7. Under the plan's completeness rule as written P2 is 5 of 7 and not met
  (§2).
- **By processing group** (no rule): Preferred Lenders, the largest group, is at 0.61 to 1.00 and inside the band at
  5 of 8 origins; Express at 0.86 to 1.35 (6 of 8); Standard and other at 0.84 to 1.12 (8 of 8).
- **Reading the errors with the programme events.** The seasonal benchmarks are above recorded at 2017-12 and
  2021-12 (E1 1.10 and 1.24), N1 also at 2011-12 (1.03); the only one above the band is N1 at 2021-12 (1.31). The year to that origin, $30.1bn, includes the months in which fees were waived and the guarantee was 90%
  (to 2021-09-30); 2022 and 2023 came in at $24.1bn and $21.7bn (`volume_monthly.csv`, summed by year). Every method
  is between 0.72 and 0.82 at 2019-12, whose window covers the relief period.

**12 months, 57 origins.** US dollars, MinT (`volume_scores.csv`, `volume_rules.json`, `volume_us_by_origin.csv`):

| Method | Mean absolute log error | Median forecast ÷ recorded | Origins below recorded | Diebold–Mariano p against E1 |
|---|---|---|---|---|
| E1 | 0.115 | 0.97 | 56% | |
| N1 | 0.142 | 0.92 | 63% | 0.03 |
| N2 | 0.152 | 0.91 | 67% | 0.02 |
| V2a | 0.158 | 0.85 | 91% | 0.15 |
| V2b | 0.158 | 0.86 | 86% | 0.10 |

- **Rule P4 is not met.** V2a's error is above both benchmarks. The better benchmark is E1.
- **The test.** The loss is the absolute log error of the 12-month US dollar total at each origin. The
  Diebold–Mariano statistic uses the Harvey–Leybourne–Newbold correction and a Bartlett kernel over three lags, the
  number of neighbouring origins whose windows overlap. V2a against E1: mean loss difference 0.043, statistic 1.44,
  p = 0.15. E1 is better than V2a on average, and the difference is not significant at 5%. E1 is significantly better
  than N1 and N2.
- **Macro path and counts.** V2a and V2b have the same 12-month error; at 24 months the realised path gives the
  smaller one (0.192 against 0.228). For counts, V2a (0.095) is level with E1 (0.096) at 12 months and behind at 24
  (0.135 against 0.080).
- **The dollar shortfall is in the average loan size.** Counts and dollars are forecast as separate series, so
  their ratio gives an implied average loan size. At 24 months V2a's count forecasts are 0.85 to 1.42 of recorded
  (mean 1.04) and its implied average size 0.63 to 0.91 (mean 0.81), below recorded at all eight origins; E1's
  implied size averages 0.96. At 12 months V2a's implied size is below recorded at 57 of 57 origins (median 0.87)
  and E1's at 35 (median 0.98) (`volume_dec_origins.csv`, `volume_us_by_origin.csv`, dollar ratio ÷ count ratio).
  The growth the registered model lacks is growth in the size of loans.
- **Other levels.** E1 has the lowest 12-month dollar error at every level: processing group 0.133, division 0.135,
  cell 0.176, against 0.152, 0.160 and 0.204 for V2a. Scaled by the in-sample seasonal-naive error (RMSSE), dollars
  are above 1 for every method at every level (1.02 to 1.71) and counts below 1 (0.66 to 0.89) (`volume_rmsse.csv`).

## 5. Part 3. The balance 24 months ahead

Balance at T+24 = remaining balance of the book at T and of the loans disbursed in month T + balance of new loans.
New loans are represented by the loans first disbursed in the same cell in months T−11 to T (27,791 to 40,048
loans; no cell needed the fall-back to its processing group, `book_rules.json`), weighted to the forecast dollars of
each month, entering at age 0 and run through the hazards fitted at T. On recorded data, balance at T less
amortisation and exits plus new lending equals the balance at T+24 to rounding, and a fresh projection of the book
reproduces Part 1 (`book_checks.csv`).

Forecast ÷ recorded estimated balance at T+24, US, M1 with the realised macro path (`book.csv`; the fourth column is
the remaining balance of the book at T alone, from `runoff.csv`):

| Origin | Recorded balance at T+24 | From new loans, recorded | Book at T only (Part 1) | With V2a (rule P3) | With E1 | With N1 | With recorded volume |
|---|---|---|---|---|---|---|---|
| 2009-12 | $51.9bn | 42% | 0.70 | 0.77 | 0.75 | 0.68 | 0.82 |
| 2011-12 | $60.5bn | 40% | 0.96 | 0.93 | 0.94 | 0.98 | 0.98 |
| 2013-12 | $72.1bn | 45% | 1.04 | 0.90 | 0.95 | 0.93 | 1.02 |
| 2015-12 | $86.6bn | 45% | 1.05 | 0.88 | 0.97 | 0.96 | 1.02 |
| 2017-12 | $92.9bn | 40% | 1.04 | 0.97 | 1.06 | 1.06 | 1.02 |
| 2019-12 | $107.9bn | 42% | 0.95 | 0.88 | 0.89 | 0.88 | 0.97 |
| 2021-12 | $111.3bn | 38% | 0.96 | 0.96 | 1.06 | 1.09 | 0.97 |
| 2023-12 | $125.3bn | 40% | 0.94 | 0.87 | 0.89 | 0.89 | 0.96 |
| Within 0.90–1.10 | | | 7 of 8 | 4 of 8 | 5 of 8 | 5 of 8 | 7 of 8 |
| Mean absolute log error | | | 0.085 | 0.113 | 0.095 | 0.113 | 0.050 |

- **Rule P3 is not met**, 4 of 8. The misses are 2009-12, 2015-12, 2019-12 and 2023-12, all from below. The ratio at
  2013-12 is 0.9035 and counts as inside.
- **Where the miss comes from.** New loans are 38% to 45% of the recorded balance at T+24, so a volume forecast that
  is a quarter low takes roughly a tenth off the balance. With recorded volume the balance is inside the band at 7 of
  8 origins and the error more than halves (0.050 against 0.113). The one origin still outside, 2009-12 (0.82), is
  the origin where the book's own remaining balance is at 0.70: there the book takes 16.9% of the recorded total off
  the forecast and new loans 6.0%, so the miss is a runoff miss. Averaged over the eight origins, recorded volume
  removes 7.3 of the 10.4 points of under-forecast (70%).
- **What the recorded-volume column does and does not show.** With recorded volume the new-loan part of the balance
  is 0.97 to 1.00 of recorded, because new loans lose little of their balance in their first two years. That column
  is therefore the remaining-balance result of §3 with recorded data added, and carries the same caveat: it shows
  that volume is where the error is, not that the hazards forecast runoff well.
- **Offsetting errors inside the band.** The book's remaining balance is over-forecast by 2.3% to 2.6% of the total
  balance at the 2013 to 2017 origins and under-forecast by 2.4% to 3.6% at 2011 and at 2019 to 2023. At 2013-12 the
  total (0.9035) is inside the band only with that offset; without it the ratio would be 0.88. With eight origins a
  count inside a band can turn on one such case, so the signed ratios and the mean absolute log error in the table
  are the better summary.
- **No registered volume method meets the balance band at 6 of 8** with M1: E1, N1 and N2 are at 5, V2b at 4. With
  M1v the counts are 7 for E1 and 5 for V2a. These combinations carry no rule.
- **A trend in the book balance does about as well as the best registered forecast** (no rule; computed from the
  published tables at the seven origins that have a previous one). The book balance at T plus its change over the
  previous 24 months (`book_balance` in `runoff.csv`) is within 10% of the balance at T+24 at 7 of 7 origins with
  an error of 0.068, about the same as M1 with E1 (5 of 7, 0.068) and lower than the registered combination (4 of
  7, 0.092). It leaves out the loans of month T, so it leans low by about a month of lending. The balance at T held
  flat is within 10% at 2 of 8 (0.161).
- **By processing group and at 12 months.** With V2a, Preferred Lenders is inside the band at 3 of 8 origins (0.76
  to 0.97), Express at 6 (0.82 to 1.06), Standard and other at 7 (0.76 to 1.02). At T+12 the registered combination
  is within 10% at 7 of 8 origins (0.89 at 2009-12).
- **New loans and charge-off dollars.** Loans disbursed after T account for 0.2% to 1.0% of recorded charge-off
  dollars in the 24 months ($2.6m to $13.4m); the forecast puts their share at 2.7% to 3.8% (M1, V2a). With recorded
  volume, M1 forecasts 8.1 to 16.6 times their recorded charge-off dollars and 108 times at 2019-12; M1v forecasts 1.9
  to 11.5 times, and 26 times at 2019-12 (`book.csv`, `pred_co24_new` ÷ `act_co24_new`). Their recorded share is small,
  but the forecast error need not be: at 2019-12 the registered combination over-forecasts their charge-off dollars
  by $250m, 27% of all recorded charge-off dollars in the window. The last window's recorded charge-off dollars of
  new loans, carried forward, have a mean absolute log error of 0.63 at the seven origins that have a previous
  window (ratios 0.30 to 5.05), against 2.61 for the registered combination and 2.72 with recorded volume, and are
  closer at every one of the seven. The hazards' forecast for new loans is not usable (§7.4).

## 6. Part 4. Projection, 2026-10 to 2028-12

The plan prescribes V2 for new volume only if P2 and P4 are both met. They are not, so the benchmark with the lowest
12-month error, E1, is used for both scenarios, and V2's scenario difference is shown as a labelled sensitivity.

- **Book and scenarios.** The 232,292 loans of the credit-loss study's lifetime estimate, with its final fits (M1 and
  M1v), severity and scenario paths. The first 12 months of the book's charge-off dollars reproduce that study's path
  to 2 × 10⁻¹³ (`projection_checks.csv`). The scenarios are hypothetical paths, not forecasts.
- **Two alignments.** The scenario paths start in 2026Q1, as in the credit-loss study, so 2026Q1–Q3 carry scenario
  values rather than published data; with published values the credit-loss estimates moved by 0.01 points or less
  (credit-loss finding L12), a re-run not repeated here. The starting balance is the recorded book, while the
  $2.04bn added for 2026-09 counts as new lending, so the share from loans not yet on the book includes loans
  estimated to have been disbursed in 2026-09.
- **Volume.** Fitted on 2001-01 to 2026-08. For 2026-09 only the forecast in excess of recorded first disbursements
  is added: E1 forecasts $2.28bn for the month, $0.24bn is recorded, and $2.04bn is added (`projection_volume.csv`,
  `projection_summary.csv`). New loans are represented by the loans disbursed in the same cell in the last 12 complete
  months. `volume_monthly.csv` shows 2026-09 as zero because a loan counts as new once it has been open for a month;
  the $0.24bn is the gross approval of the loans first disbursed in that month.
- **The volume benchmark is close to flat.** E1 forecasts $24.5bn for 2027 and $24.7bn for 2028, against $27.3bn
  recorded in 2025 and $25.8bn in the 12 months to 2026-08 (`projection_volume.csv`, `volume_monthly.csv`). The last
  two fitted months have completeness ratios of 0.94 and 0.85 (`recording_check.csv`), so the series may end low.
  The projected balance and the share from new loans inherit this.

US, volume E1 (`projection_summary.csv`; exits summed from `projection_monthly.csv`):

| Scenario | Charge-off hazard | Balance 2026-09 | Balance 2028-12 | From loans not yet on the book | New volume, 27 months | Exits, 27 months | Charge-off dollars, nine quarters | of which loans not yet on the book | Lender's share |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | M1 | $128.4bn | $133.5bn | 39.4% | $55.4bn | $32.3bn | $3.03bn | 4.6% | $0.74bn |
| Baseline | M1v | $128.4bn | $134.4bn | 39.1% | $55.4bn | $31.3bn | $1.92bn | 4.9% | $0.46bn |
| Severely adverse | M1 | $128.4bn | $135.3bn | 38.9% | $55.4bn | $30.1bn | $6.36bn | 4.2% | $1.55bn |
| Severely adverse | M1v | $128.4bn | $138.4bn | 38.2% | $55.4bn | $26.7bn | $2.71bn | 4.7% | $0.65bn |

- **About two fifths of the 2028-12 balance comes from loans not yet on the book**, and under 5% of the nine-quarter
  charge-off dollars. The second figure rests on the new-loan charge-off forecast that §5 and §7.4 show is too high.
- **The direction of the balance under stress is an assumption, not a result.** With the same volume in both
  scenarios the balance is higher under the severely adverse scenario ($135.3bn against $133.5bn with M1): charge-off
  dollars rise, but total exits fall ($30.1bn against $32.3bn) because the payoff hazard slows by more. The back-test
  does not support that response: with the realised macro path the payoff forecasts were worse than with macro held
  at T (§3). With V2's volume instead the order reverses ($125.8bn against $134.0bn, last bullet). Neither the payoff
  response nor the volume response to a scenario is validated here.
- **The choice of charge-off hazard moves charge-off dollars more than it moves the balance**: $3.03bn against
  $1.92bn under the baseline, with balances of $133.5bn and $134.4bn.
- **Labelled sensitivity, not used.** V2 forecasts $56.1bn of new volume under the baseline and $45.5bn under the
  severely adverse scenario, which would put the 2028-12 balance at $134.0bn and $125.8bn (M1). Rule P4 found no
  evidence that the macro terms improve the volume forecast, so this difference is a model assumption.


## 7. After the registered results

The four rules are closed and nothing below replaces them. Four further rounds were run on 2026-12-02. Each round's
candidates, choice rule and check set were written before any candidate was fitted
(`docs/loan_book_followup_round1.md`, `docs/loan_book_followup_round2.md`, `docs/loan_book_followup_round3.md`,
`docs/loan_book_followup_round4.md`). The full record is
`docs/loan_book_followup_record.md`; outputs are in `reports/p4x/`. All of it was specified after
the registered results had been seen, so the eight registered origins are a development set here, not a test.

- **Round 1.** Development: the eight registered Decembers and, for volume, the 57 quarter-ends at 12 months. Check:
  December of even years 2010–2022 (seven). Choice: lowest mean absolute log error on the development set; for volume
  among methods that use no macro value after T.
- **Round 2.** Development: all fifteen Decembers 2009–2023. Check: June 2010–2023 (fourteen), where the registered
  share of origins, 6 of 8, corresponds to 11 of 14. Choice: as before, and the registered payoff logit B is kept
  unless beaten by more than 0.02.
- **Round 3.** No check set is left. One table for the balance at all 29 origins beside forecasts from history
  alone, new-loan dollars as counts times loan size, and a forecast frozen for later scoring (§7.6).
- **Round 4.** What a user of the recommended forecast would still ask: the drift model alone, accuracy by
  processing group, the bias and an interval, a replay of the scoring rule, one origin not scored before (2024-06),
  new lending going into a downturn, and which forecast to use for loss dollars (§7.7).

### 7.1 What the registered tables showed before any candidate was written

- **Exit dollars and new-loan charge-offs.** The level miss on long-dated loans (§3) and the over-forecast in the
  last bullet of §5.
- **The schedule understates balances at charge-off.** For the charged-off loans of the eight books, the estimated
  balance at charge-off on the recorded term sums to 0.56 of the recorded gross charge-off amount (0.52 to 0.60 by
  origin; `runoff_dev.csv`, `act_exit_chargeoff_balance` ÷ `act_chargeoff_dollars`); over all charged-off loans in
  the window the follow-up record gives 0.59. Two readings fit and the data cannot separate them: a term revised
  after default (credit-loss finding L1), or loans that stop amortising between default and charge-off. Either way
  the estimated balance of a loan near charge-off is too small, on the forecast side as well as the recorded side,
  so a second measure that counts charge-off exits in charge-off dollars is reported beside the registered one.
- **Volume.** V2a is below the recorded 12-month total at 91% of the 57 origins (mean ratio 0.87) and E1 at 56%
  (0.98) (`volume_dev.csv`). V2 takes a seasonal difference with no constant, so it carries no growth.

### 7.2 Volume

US dollars, mean absolute log error (`volume_dev.csv`, `volume_check.csv`, `r2_volume_check.csv`). The last column is
the number of June origins inside 0.75–1.25, for the four methods scored there.

| Method | 12 months, 57 origins | Below recorded, 12 months | 24 months, eight registered Decembers | 24 months, seven even-year Decembers | 24 months, fourteen Junes | Junes inside the band |
|---|---|---|---|---|---|---|
| V2a, registered | 0.158 | 91% | 0.192 | 0.224 | 0.206 | 11 |
| S0: V2 without macro terms | 0.168 | 96% | 0.219 | 0.242 | | |
| S1: S0 with drift | 0.126 | 61% | 0.125 | 0.152 | 0.144 | 14 |
| V3a: V2 with drift, realised macro (not eligible) | 0.121 | 60% | 0.114 | 0.132 | | |
| V3b: V2 with drift, macro held at T | 0.144 | 61% | 0.155 | 0.170 | | |
| E1, registered benchmark | 0.115 | 56% | 0.151 | 0.148 | 0.143 | 13 |
| C1: mean of E1 and S1 (chosen in round 1) | 0.113 | 61% | 0.135 | 0.148 | 0.126 | 13 |

- **The registered model's shortfall comes from the missing growth term; removing the macro terms does not help.**
  Removing them makes the error a little larger on every set (S0: 0.168 against 0.158, 0.219 against 0.192, 0.242 against
  0.224). Adding a drift lowers it by a quarter to two fifths (S1). The growth that matters is in the average loan
  size (§4).
- **With the drift in, a gain from the macro terms cannot be detected.** The realised path lowers the error on all
  three sets (V3a against S1), but the difference is far from significant (Diebold–Mariano p = 0.72 at 12 months),
  and 57 overlapping origins cover about 14 years, so the test has little power. The path held at T raises the
  error. The fair reading is "not detectable at this sample size", not "no effect".
- **No candidate is distinguishable from exponential smoothing.** C1 against E1 at 12 months: p = 0.84. C1 and E1 are
  tied on the even-year Decembers. A1 and C2, also in the candidates file, are at 0.122 at 12 months.


### 7.3 Balance at T+24 and exit dollars

Balance at T+24, charge-off hazard M1, realised macro path: origins inside 0.90–1.10, then mean absolute log error
(`reports/p4x/book.csv`, `r2_book_check.csv`).

| Payoff | Volume | Eight registered Decembers | Seven even-year Decembers | Fourteen Junes |
|---|---|---|---|---|
| B, registered | V2a, registered | 4, 0.113 | 5, 0.096 | 10, 0.094 |
| B | E1 | 5, 0.095 | 6, 0.059 | 11, 0.065 |
| B | S1 | 7, 0.085 | 7, 0.063 | 13, 0.062 |
| B | C1 | 7, 0.089 | 6, 0.060 | 12, 0.060 |
| RC | C1 (pair fixed in advance, round 1) | 6, 0.066 | 5, 0.072 | |
| CRAh | C1 (pair fixed in advance, round 2) | | | 12, 0.054 |
| B | Recorded volume | 7, 0.050 | 7, 0.028 | 14, 0.027 |

Exit dollars of the book over 24 months, charge-off hazard M1: origins inside 0.85–1.15, then mean absolute log error
(`runoff_dev.csv`, `runoff_check.csv`, `r2_runoff_dev.csv`, `r2_runoff_check.csv`).

| Payoff | Round 1 development (8) | Round 1 check (7) | Round 2 development (15) | Round 2 check (14) |
|---|---|---|---|---|
| B, registered | 2, 0.288 | 4, 0.180 | 6, 0.238 | 8, 0.173 |
| R0 run rate, registered benchmark | 2, 0.230 | 2, 0.208 | 4, 0.220 | 6, 0.186 |
| RC: trailing 12-month factor (chosen in round 1) | 3, 0.228 | 5, 0.144 | 8, 0.189 | 7, 0.156 |
| RCh: half-strength trailing factor | | | 7, 0.189 | 8, 0.143 |
| CRAh: real estate terms and half-strength factor (chosen in round 2) | | | 9, 0.185 | 9, 0.126 |
| CR / CRA / ER | | | 7, 0.229 / 9, 0.231 / 7, 0.213 | 10, 0.161 / 10, 0.159 / 7, 0.167 |
| IA / NM / AW | 4, 0.274 / 2, 0.279 / 2, 0.284 | 4, 0.153 / 4, 0.181 / 4, 0.182 | | |

- **Balance.** With E1, S1 or C1 for volume and the registered payoff hazard, the balance at T+24 is within 10% at 11
  to 13 of 14 June origins (E1 11, C1 12, S1 13) against 10 for the registered combination, and at 6 to 7 of the 7
  even-year Decembers against 5. Most of the gain is at the eight registered origins, where the candidates were
  designed: S1 and C1 give 7 of 8, E1 5 of 8, the registered combination 4. The one pair fixed in advance in round 1
  (RC with C1) gives 5 of 7 on its check set, the same as the registered combination. On origins not used for the
  design the gain is therefore one to three origins, and three of the registered combination's ten June passes are at
  0.903 to 0.904.
- **The growth models still under-forecast volume at some origins.** S1's 24-month volume is 0.775 of recorded at
  2013-12, 0.797 at 2015-12 and 0.770 at 2014-12 (`volume_dev_by_origin.csv`, `volume_check_by_origin.csv`). At the
  first two the balance is inside the band with help from the over-forecast of the book's remaining balance (§5).
- **Exit dollars.** A half-strength trailing factor lowers the error, with or without the real estate terms. No
  candidate reaches the registered share of origins on any set (6 of 8, or 11 of 14).
- **RC does not help the balance.** On the even-year Decembers it is worse than B for every volume source. It
  over-corrects at turning points (2011-12: 0.83; 2022-12: 1.60).
- **Charge-off exits in charge-off dollars.** On this measure B is inside the band at 4 of 8 registered origins
  (registered measure: 2) and 3 of 7 even-year Decembers (registered measure: 4). The second measure mixes exit
  balances for payoffs with loss dollars for charge-offs (severity × gross approval against the gross charge-off
  amount), so it is a sensitivity to how charge-off exits are counted, not an exit-balance measure.
- **Remaining balance of the book at T+24** with B: within 10% at 7 of 8, 7 of 7 and 14 of 14.

### 7.4 Charge-offs of loans disbursed in T+1 to T+24

These runs give the hazards the loans actually disbursed in T+1 to T+24, with their amounts and months, to isolate
the charge-off forecast from the volume forecast; they cannot be run at T. Forecast ÷ recorded, mean absolute log
error of counts / dollars (`r2_chargeoff_new_dev.csv`,
`r2_chargeoff_new_check.csv`):

| Hazard | Fifteen Decembers | Fourteen Junes | Junes without 2019-06 and 2020-06 |
|---|---|---|---|
| M1, registered | 1.44 / 2.59 | 1.54 / 2.69 | 1.24 / 2.35 |
| M1v | 0.76 / 1.70 | 0.89 / 1.67 | 0.70 / 1.38 |
| M1vi: M1v with amount × age | 0.66 / 0.98 | 0.73 / 1.07 | 0.56 / 0.83 |

- **Counts.** M1 forecasts 1.8 to 6.8 times the recorded count at the December origins, and 34.7 times at 2019-12; at
  the June origins 1.6 to 6.8 times, 50.7 at 2019-06 and 17.2 at 2020-06. Outside the 2019 and 2020 origins M1v is at
  0.36 to 3.57 and M1vi at 0.34 to 2.77.
- **Dollars.** With M1vi the median forecast is still 2.1 times recorded at the December origins and 2.8 times at
  the June origins. Charge-off dollars are forecast as hazard × severity × gross approval, and the young loans that
  are charged off are small: at 2010-06 the forecast is $188k per expected charge-off under M1 and $104k under M1vi,
  against $42k recorded per charge-off (`pred_dollars` ÷ `pred_n`, `act_dollars` ÷ `act_n`). With M1vi the expected
  loss per charge-off is above recorded at all 15 December and all 14 June origins (median 1.77 and 1.62 times).
- **Round 1** tried a trailing factor by loan-age band (M1a, M1va). It roughly halves M1's count error and is not
  distinguishable from M1v (`chargeoff_age_dev.csv`, `chargeoff_age_check.csv`).
- **Open.** No candidate brings the dollars of young-loan charge-offs near recorded.

### 7.5 Limits of this evidence

The scripts of both rounds were checked for look-ahead and the tables above re-derived from the CSVs. No outcome dated
after T was found in any forecast, factor, fit or template, beyond the realised macro path and the recorded term,
both documented. The limits below are those recorded in `docs/loan_book_followup_record.md`.

1. **Specified after the results were seen.** Every candidate was written with the registered tables in view.
2. **The check origins are not an independent sample.** The even-year Decembers overlap the registered windows by 12
   months. Each June window shares 18 of its 24 months with each neighbouring December window, and the June log
   errors correlate at 0.92 (CRAh) to 0.95 (B) with the mean of the two neighbouring December errors (computed from
   `r2_runoff_dev.csv` and `r2_runoff_check.csv`). They are origins not used for the choice, nothing more.
3. **The volume check is weaker still.** The 57 quarter-end origins used to choose C1 include the seven even-year
   Decembers and the fourteen Junes, so the first 12 months of every 24-month check window entered the choice.
   Dropping the even-year Decembers from the choice (50 origins) still gives C1.
4. **More was run at the check origins than specified.** Round 1's check runs print every candidate, not only the
   chosen ones. Round 2 ran all seven payoff candidates and ten payoff–volume combinations where five were
   specified. The tables show the specified rows and label the others.
5. **The round 1 balance table is descriptive.** Its script was not in the candidates file, was written after the
   volume check table existed, runs both sets in one pass, and includes S1, which was not the chosen volume method.
   The pair fixed in advance was RC with C1. Round 2 fixed its combinations before the run.
6. **The choices were near ties.** Round 1 payoff: RC 0.22811, RCg 0.22816, run rate 0.22990. Round 2: CRAh leads RC
   and RCh by 0.004 to 0.005 on the development set, and leaving out any one of the last three Decembers would have
   made RCh the choice.
7. **The exit-dollar gain of CRAh is not broad.** Its error is lower than B's at 9 of 14 June origins and higher at 5
   (sign test p = 0.42). Three origins (2010-06, 2011-06, 2023-06) supply 72% of the gain. About two thirds of the
   gain comes from the half-strength trailing factor and one third from the real estate terms.
8. **The real estate terms use the realised price path** for T+1 to T+24, as the registered macro terms do. No
   version with the path held at T was run. The coefficient is unstable: about 1.2 at 2009-12, 0.06 to 0.42 at the 2010 to 2019
   origins and 0.78 to 1.30 from 2020-06 (CRA) (`r2_coef_dev.csv`, `r2_coef_check.csv`). The series is the final vintage of the Fed
   file.
9. **The young-loan choice in round 1 used a narrower population than specified.** The candidates file names the
   book and the new loans up to 24 months old; the choice recorded before the check scored new loans only and picked
   M1v (0.728). On both, the lowest is M1va (0.607; M1v 0.625). The three are not distinguishable.
10. **Trailing factors and code state.** The factors are estimated on the non-hold-out states and applied to the
    whole book; in the round 2 balance assembly also to the loans of month T and to new loans. The 0.25 cap binds
    twice (charge-off factor, ages 1–24, 2016-12 and 2022-12; `recal_check.csv`). The round 1 runoff script was edited
    between its development and check runs to save the fitted models; the development numbers were re-derived after.
    The seasonal ARIMA candidates are refitted without the AR term when the first fit does not converge.
11. **The recorded term** enters the forecast balances (the start-of-month balance in exit dollars, the remaining
    balance, the weights of the payoff factor), not any hazard. For loans charged off after T it reflects revisions
    made after T. The size of the effect cannot be measured because the original term is not in the data.
12. **Band-edge cases on the June origins.** Balance with B and V2a at 0.9029, 0.9041 and 0.9030, and with B and S1 at
    0.90035, count as inside. Volume V2a at 0.749 and exits CRAh at 1.153 count as outside.

### 7.6 Round 3: all origins in one table, counts and loan size, and a frozen forecast

By round 3 every origin had been seen, so it has no check set. It puts the balance at all 29 origins in one table
beside two forecasts from history alone, splits new-loan dollars into counts and loan size, and leaves a forecast
on record for dates still to come (`docs/loan_book_followup_round3.md`, written before the runs; outputs
`r3_*.csv` and `forward_*`).

**Balance at T+24, all 29 origins.** Payoff hazard B and charge-off hazard M1 as registered, realised macro path:
origins inside 0.90–1.10, then mean absolute log error (`r3_book_summary.csv`). The script first reproduces every
ratio it shares with `reports/p4/book.csv` and with rounds 1 and 2.

| Method | Eight registered Decembers | Seven even-year Decembers | Fourteen Junes | All 29 |
|---|---|---|---|---|
| Hazards + V2a, registered | 4, 0.113 | 5, 0.096 | 10, 0.094 | 19, 0.099 |
| Hazards + E1 | 5, 0.095 | 6, 0.059 | 11, 0.065 | 22, 0.072 |
| Hazards + C1 | 7, 0.089 | 6, 0.060 | 12, 0.060 | 25, 0.068 |
| Hazards + K2 | 6, 0.084 | 6, 0.059 | 12, 0.058 | 24, 0.065 |
| Hazards + recorded volume | 7, 0.050 | 7, 0.028 | 14, 0.027 | 28, 0.034 |
| Trend: book balance at T plus its change over the previous 24 months | 7, 0.084 | 6, 0.054 | 12, 0.055 | 25, 0.063 |
| No change: book balance at T | 2, 0.161 | 2, 0.160 | 3, 0.157 | 7, 0.159 |

- **The hazards with C1 match the trend; they do not beat it.** Both are inside the band at 25 of 29 origins. The
  trend has the lower error (0.063 against 0.068), C1 is the closer of the two at 17 origins, and the difference is
  not significant (Diebold–Mariano p = 0.50; the 29 origins overlap). Under the rule written before the run, a tie
  makes this combination the recommended one. What it adds to the trend is not accuracy: it gives the split into
  runoff and new lending, by processing group, which a trend in the balance cannot.
- **On the balance definition of its target, the trend is the closer of the two** (added 2026-12-03;
  `scripts/83_p4x_trend_definition.py`, `r4_trend_same_definition.csv`). The trend in the table starts from the
  book balance at T, which leaves out the loans first disbursed in month T; the recorded balance at T+24 counts the
  loans of its own month, and the hazard forecast starts from the book and the loans of month T together. Those
  loans are 2.4% of the book balance on average (1.5% to 3.6%), so the trend as computed leans low by that much.
  With every balance on the target's definition the trend is still inside the band at 25 of 29 origins (outside
  at 2009-12, 2010-06, 2018-06 and 2021-12); its error falls from 0.063 to 0.056 and its mean ratio rises from
  0.964 to 0.987. It is then the closer of the two at 20 origins and C1 at 9. The difference is still not
  significant (p = 0.17), so the outcome under the rule is unchanged, but on this measure the trend is ahead and
  C1's 17 of 29 above owes to the definition. The no-change benchmark moves from 7 to 8 origins (error 0.135).
  The trend forecast frozen for scoring ($145.0bn) is on the book definition and is scored as frozen.
- **Both miss after the two downturns.** The hazards with C1 are outside the band at 2009-12, 2010-06, 2020-06 and
  2020-12, the trend at 2009-12, 2010-06, 2010-12 and 2020-06. New-loan dollars rose 72% from 2009 to 2011 and 66%
  from 2020 to 2021, under the fee relief of those years (`docs/loan_book_programme_events.md`).
- **With recorded volume the count is 28 of 29.** The one miss is 2009-12, the runoff miss of §5. What is left to
  forecast, once runoff is taken from the hazards, is new lending.
- **The trend at the registered origins.** §5 scores it at the seven origins that have a previous registered one
  (7 of 7). With the book balance 24 months before 2009-12 computed as well it is 7 of 8; 2009-12 is at 0.82.

**New-loan dollars as counts times loan size.** K0 to K2 multiply the registered E1 count forecasts by the average
loan size of the processing group over the last 12 months, held (K0), growing at its rate over the last 24 months
(K1) or at its rate since 2001 (K2). No model is fitted. US dollars, mean absolute log error (`r3_volume.csv`):

| Method | 12 months, 57 origins | 24 months, all 29 origins | Origins inside 0.75–1.25, of 29 |
|---|---|---|---|
| V2a, registered | 0.158 | 0.207 | 22 |
| E1 | 0.115 | 0.146 | 27 |
| C1 | 0.113 | 0.134 | 27 |
| K0 | 0.120 | 0.153 | 27 |
| K1 | 0.123 | 0.157 | 25 |
| K2 | 0.117 | 0.133 | 26 |

- **The split was not adopted.** K2 has the lowest 12-month error of the three, above C1's, so by the rule written
  before the run C1 stays the volume method (`r3_choice.json`). K2, C1 and E1 are not distinguishable (p = 0.77 and
  0.87 for K2 against C1 and E1).
- **Counts and size are each close to unbiased, and each carries about half the error.** With K2, forecast ÷
  recorded averages 0.99 for counts and 1.00 for size at 12 months (0.97 and 1.01 at 24); the mean absolute log
  errors are 0.096 and 0.084 (0.125 and 0.109). The macro terms give no measurable gain for counts either: the
  registered count forecasts have an error of 0.095 with the macro model on the realised path against 0.096 for E1
  (p = 0.94; `reports/p4/volume_us_by_origin.csv`).
- **Most of the registered shortfall was in the starting level, not in growth inside the window.** Holding size at
  its last-12-month value leaves it at 0.96 of recorded at the eight registered Decembers, where the size implied
  by V2a was 0.81 (§4). V2 takes a seasonal difference with a seasonal moving-average term and no constant, so its
  level is a weighted average of the same month in earlier years; lending had moved on.
- **Loan size moved in steps.** Average size rose 21% and 36% in 2010 and 2011 and 18% and 20% in 2020 and 2021,
  the years of the higher loan limit and of the fee waivers, and fell in 2022 to 2024; counts fell 30%, 21% and 20%
  in 2008, 2009 and 2020 (`r3_volume_by_year.csv`). Extrapolating a step as a growth rate (K1) overshoots: 1.18 of
  recorded 24-month dollars at 2011-12, 1.41 at 2021-12 and 1.33 at 2022-06. The dates coincide with the programme
  changes; no test of cause was run.

**Where the volume error matters.** Loans made after the origin are 0.2% to 1.0% of the charge-off dollars recorded
over the next 24 months, and replacing the forecast volume by the recorded one changes the 24-month charge-off
forecast by 0.9% at most (`r3_chargeoff_parts.csv`). Over two years the loss in dollars is decided by the loss rate
on the book; the volume forecast matters for the balance. The hazards' own forecast for loans not yet made is $64m
to $253m against $3m to $13m recorded (§5).

**A range in place of a scenario response.** No back-test here supports a modelled response of new lending to a
scenario (§4, §6). The registered projection puts 39% of the 2028-12 balance in loans not yet made, so each 10% of
new lending over the 27 months is 3.9% of that balance (`r3_balance_sensitivity.csv`):

| New lending, 2026-09 to 2028-12 | −30% | −20% | −10% | as projected | +10% | +20% |
|---|---|---|---|---|---|---|
| Balance at 2028-12 | $117.7bn | $123.0bn | $128.2bn | $133.5bn | $138.7bn | $144.0bn |

For scale, new-loan dollars fell 28% from 2007 to 2009 and then rose 72% to 2011; they fell 6% in 2020 and rose 66%
in 2021.

**Forecast frozen on 2026-12-02.** Origin 2026-08 for volume and the book at 2026-09, Fed baseline, hazard M1
(`forward_volume.csv`, `forward_balance.csv`; hashes in `forward_frozen.json`). The script reproduces the registered
projection for E1 before writing. The balance at 2026-09 is $128.4bn: the book of $128.2bn, which the no-change row
holds, plus $0.2bn of loans disbursed in 2026-09 and recorded so far.

| Method | Balance 2026-12 | 2027-12 | 2028-12 | New lending 2027 | 2028 |
|---|---|---|---|---|---|
| Hazards + C1, recommended | $131.3bn | $135.0bn | $139.1bn | $26.9bn | $28.1bn |
| Hazards + E1, the registered projection | $131.1bn | $132.5bn | $133.5bn | $24.5bn | $24.7bn |
| Hazards + K2 | $130.9bn | $132.6bn | $134.7bn | $24.9bn | $25.9bn |
| Trend, pro rata | $130.0bn | $137.5bn | $145.0bn | | |
| No change | $128.2bn | $128.2bn | $128.2bn | | |

At each quarterly release of the SBA file, on months that pass the completeness check of deviation D1, the scores
are: cumulative forecast ÷ recorded new-loan dollars since 2026-09 (band 0.75–1.25), the same for counts and for
average size, and forecast ÷ recorded balance (band 0.90–1.10). A method outside its band at two releases in a row
is refitted and the change recorded. Scores are appended to `forward_scores.csv`; no frozen number is edited. The
forecasts for 2028-12 run from $133.5bn to $145.0bn, so the scores will separate them.

**Limits of round 3.** Every origin had been seen when C1 was put beside the trend, and C1 was chosen in round 1
on 12-month scores that include all 29 origins; the 25 of 29 describes the past. The first run of the forward
script wrote the two history-alone rows from an empty book and was rewritten the same day; the model rows did not
change (`docs/loan_book_followup_record.md`). The sensitivity table scales the registered projection, not the frozen
forecast.

### 7.7 Round 4: the recommended forecast by group, with an interval, at one more origin and in downturns

Round 4 answers what a user of the recommended combination would ask next (`docs/loan_book_followup_round4.md`,
written before the runs; outputs `r4_*.csv` and `forward_walk.csv`; all tables in
`docs/loan_book_followup_record.md`). No registered result and no frozen number is changed.

**The drift model alone, and the bias.** Balance at T+24, all 29 origins (`r4_book_summary.csv`):

| Method | Inside 0.90–1.10 | Mean absolute log error | Mean forecast ÷ recorded |
|---|---|---|---|
| Hazards + S1, the drift model alone | 27 | 0.069 | 0.948 |
| Hazards + C1, recommended | 25 | 0.068 | 0.952 |
| Trend in the book balance | 25 | 0.063 | 0.964 |
| Hazards + recorded volume | 28 | 0.034 | 0.985 |

- S1 is inside the band at two more origins than C1 (it is outside only at 2009-12 and 2010-06). The errors are
  the same, S1 is the closer of the two at 12 origins of 29, and the difference is not significant (p = 0.93). C1
  stays the recommended method because it was chosen in round 1, on the 12-month volume error, before any balance
  had been computed; choosing S1 now would be choosing on the result.
- The forecasts are low. With C1 the forecast is below the recorded balance at 23 of 29 origins, by 5% on average:
  7% at the 13 origins to 2015-12 and 3% at the 16 from 2016-06.

**By processing group.** Origins inside 0.90–1.10 of 29, then mean absolute log error (`r4_group_summary.csv`).
Preferred holds 75% of the balance, Standard/other 21% and Express 3%.

| Method | Express | Preferred | Standard/other |
|---|---|---|---|
| Hazards + V2a, registered | 24, 0.050 | 10, 0.117 | 23, 0.074 |
| Hazards + C1, recommended | 21, 0.071 | 25, 0.077 | 24, 0.063 |
| Hazards + recorded volume | 19, 0.088 | 28, 0.036 | 28, 0.035 |
| Trend in the group's balance | 17, 0.087 | 22, 0.071 | 21, 0.081 |
| Trend in the group's balance, on the target's definition | 17, 0.085 | 25, 0.061 | 19, 0.085 |
| No change | 27, 0.047 | 1, 0.192 | 18, 0.128 |

The registered model's miss was in Preferred. The hazards with C1 are inside the band at more origins than the
group's own trend for Express and for Standard/other loans. For Preferred, three quarters of the balance, the
trend measured on the target's definition (§7.6; `r4_trend_same_definition_by_group.csv`, added 2026-12-03) is
inside the band at the same 25 origins and has the lower error (0.061 against 0.077). What the combination adds
over a trend is therefore the split into runoff and new lending and the two smaller groups, not accuracy in the
largest one. For Express a flat balance is the best forecast, and the hazards miss it at 10 origins even with
recorded volume.

**An interval from the past errors.** Recorded ÷ forecast over the 29 origins, hazards with C1 (`r4_interval.csv`):

| Months ahead | 10% | 50% | 90% | Lowest and highest |
|---|---|---|---|---|
| 6 | 0.990 | 1.009 | 1.027 | 0.965–1.082 |
| 12 | 0.975 | 1.019 | 1.105 | 0.956–1.142 |
| 18 | 0.965 | 1.032 | 1.130 | 0.946–1.261 |
| 24 | 0.963 | 1.047 | 1.157 | 0.925–1.329 |

Applied to the frozen forecast (`r4_forward_interval.csv`; the 24-month points are used for 2028-12):

| | Forecast | 10% | 50% | 90% |
|---|---|---|---|---|
| 2027-09 | $133.9bn | $130.6bn | $136.5bn | $148.0bn |
| 2028-09 | $137.9bn | $132.8bn | $144.4bn | $159.6bn |
| 2028-12 | $139.1bn | $133.9bn | $145.7bn | $161.0bn |

The interval is a description of 29 overlapping past errors, and a check shows how far to trust it. For each origin
from 2016-06 the 10%–90% interval was recomputed from the origins whose window had closed by then; the recorded
balance fell inside it at 8 of 16 origins (11 of 16 for the trend), where an interval that held would contain
about 13 (`r4_interval_check.csv`). The six that fell below are 2016-06 to 2018-12: the earlier windows were the ones
with the largest under-forecasts, so the interval sat too high.

**Origin 2024-06, not scored in any earlier round** (`r4_new_origin.csv`). Window to 2026-06, recorded balance
$128.3bn. Forecast ÷ recorded:

| Method | 12 months | 24 months |
|---|---|---|
| Hazards + V2a, registered | 0.927 | 0.892 |
| Hazards + S1 | 0.961 | 0.968 |
| Hazards + C1, recommended | 0.952 | 0.944 |
| Hazards + recorded volume | 0.982 | 0.974 |
| Trend | 0.936 | 0.918 |
| No change | 0.910 | 0.868 |

The recommended combination is inside the band, 5.6% low, and inside its own 10%–90% interval, whether that is computed from all 29 back-test errors or only from the 26 whose windows had closed by 2024-06 (0.96–1.16 either way). The macro path of this origin is recorded to 2025Q4; its last two quarters, 2026Q1 and 2026Q2, come from the Fed baseline scenario. The registered
combination is outside. It is one origin, its window overlaps those of 2022-12 to 2023-12, and the monthly totals
had been seen.

**The scoring rule replayed** (`r4_monitor.csv`). The rule of §7.6, replayed at the 29 origins with one release a
quarter, flagged each of the four balance misses of the recommended combination before the 24-month release and
raised no false alarm; the median first flag came at 15 months, and only one within a year. It was slow for the
registered combination, whose ratio left the band late: three of its ten misses were flagged before the 24-month
release. The bands on new-loan dollars flag earlier (both misses of C1 within 12 months). The rule is left as
frozen; `scripts/81_p4x_score.py` applies it to each later SBA file and wrote nothing on 2026-12-02, when no
quarter-end after the forecast had complete data.

**New lending going into a downturn** (`r4_early_origins.csv`, `r4_panel.csv`, `r4_panel_oos.csv`). The volume
methods were refitted at the twelve quarter-ends 2006-12 to 2009-09. Forecast ÷ recorded, dollars with C1 and
counts with exponential smoothing:

| Origin | Dollars, 12 months | 24 months | Counts, 12 months | 24 months |
|---|---|---|---|---|
| 2007-06 | 1.15 | 1.42 | 1.20 | 1.59 |
| 2007-12 | 1.15 | 1.27 | 1.37 | 1.54 |
| 2008-06 | 1.46 | 1.26 | 1.42 | 1.27 |
| 2008-12 | 1.07 | 0.92 | 0.75 | 0.63 |
| 2009-03 | 0.72 | 0.62 | 0.57 | 0.49 |
| 2019-12 | 1.12 | 0.86 | 1.24 | 1.04 |
| 2020-06 | 0.68 | 0.65 | 0.69 | 0.66 |

- Going into 2008–09 recorded dollars were about 70% of a forecast that follows recent lending, over one year and
  over two, and counts about 60%. From the trough the error turns: recorded dollars were 1.6 times the forecast
  made at 2009-03 and 1.5 times the one made at 2020-06.
- A panel of 34 states (80% of loans, 2002Q1–2025Q1) gives a response in sample: a state whose unemployment rate
  rose one point more over a year had about 5% fewer loans in a quarter than in the same quarter a year earlier (coefficient −0.049, 95% interval −0.058 to −0.040;
  −0.052 with quarter effects).
- Used for forecasting it does not help. With the coefficient estimated to each December and the realised change in
  each state's rate, the 12-month error over 18 origins is 0.111 against 0.112 unadjusted (p = 0.97), and at the
  origins 2007, 2008 and 2019 it is worse (0.251 against 0.209): the coefficient estimated to 2007 was zero, and the
  one estimated on the fall of 2008 was applied to a year in which lending recovered while unemployment kept rising.
- By the rule written before the run, no response of new lending to unemployment is established for forecasting.
  A stress case for the balance takes new lending from the range above: about 70% of the forecast going in, and
  the possibility of 1.5 times after the trough. In the table of §7.6, 70% of new lending puts the 2028-12 balance
  near $118bn.

**The frozen forecast as a walk** (`forward_walk.csv`; `78_p4x_forward.py walk` recomputes the forecast and
reproduces both frozen files before writing):

| Hazards + C1 | $bn |
|---|---|
| Balance at 2026-09 | 128.4 |
| New lending, 2026-09 (the part not yet recorded) to 2028-12 | +63.5 |
| Payoffs | −29.3 |
| Charge-offs, at balance | −3.2 |
| Scheduled repayment, including that of the new loans | −20.3 |
| Balance at 2028-12 | 139.1 |

**Loss dollars: which forecast.** Charge-off dollars of the book over 24 months at the 29 origins, from tables of
rounds 1 and 2 (`r4_loss_dollars.csv`). Carrying forward the last 24 months needs a previous window (25 origins).

| | Origins | Mean absolute log error | Mean forecast ÷ recorded | Inside 0.75–1.25 |
|---|---|---|---|---|
| M1, the registered hazard | 29 | 0.722 | 2.23 | 6 |
| M1v, with approval-era effects | 29 | 0.413 | 1.02 | 14 |
| M1v | 25 | 0.458 | 1.03 | 10 |
| Carried forward | 25 | 0.460 | 1.20 | 6 |

M1v has the lowest error, and its forecast ÷ recorded averages 1.02 (median 1.00; 0.85 with dollars summed), so under the rule written for this round the figure for the nine quarters to 2028-12 is M1v's
$1.92bn (baseline; $2.71bn severely adverse), not M1's $3.03bn. Its range is wide: recorded dollars were 0.58 to
2.38 times the M1v forecast at the 10% and 90% points, which is $1.1bn to $4.6bn around $1.92bn. That range is a rough guide: it applies 24-month errors on the book at each origin to nine quarters of the whole book. M1v does no better than carrying the last two years forward, and the rule was written when these errors had been published.

**Limits of round 4.** The trend starts from the book balance without the loans first disbursed in the origin month, which the hazard forecast includes; measured on the target's definition it is closer than C1 at 20 of the 29 origins (§7.6). The 29 origins had all been seen, and 2024-06 is one overlapping origin. The interval failed
its own check. The panel uses the 34 states whose unemployment series were on file and ends in 2025Q1. The walk and
the frozen forecast use hazard M1; with M1v the 2028-12 balance of the registered projection is $0.9bn higher.
Departures from the specification are listed in the record.

## 8. Findings log

Severity and status follow the scale of the credit-loss report. "Open" means no tested method resolves the finding
under a rule fixed before its results were seen.

| # | Severity | Status | Finding | Use limit or what was tried |
|---|---|---|---|---|
| LB1 | High | Open | Balance at T+24 with the registered combination is within 10% at 4 of 8 origins (rule P3 not met). Three of the four misses disappear with recorded volume. A trend in the book balance alone gives 7 of 7 at the origins that have a previous one | Do not use the registered combination for a 24-month balance. With C1 for volume the count is 25 of 29 origins against 19, the same as the trend; every origin had been seen (§7.6) |
| LB2 | High | Open | Exit dollars of the book are within 15% at 2 of 8 origins (rule P1 not met); a run rate does as well. The miss is a level miss on loans with more than 36 months to maturity, which hold 93–98% of payoff dollars | Not for forecasts of payoff dollars. A half-strength trailing factor lowers the error and reaches the registered share on no set; three origins supply 72% of the gain |
| LB3 | Medium | Open | The registered volume model carries no growth: below recorded at 91% of 57 origins, all eight 24-month forecasts low. Rule P2 was met with two origins below the band and two more below 0.80. The shortfall is in the implied average loan size (0.81 of recorded at 24 months; below recorded at 57 of 57 origins at 12 months), not in counts. Holding size at its last-12-month value leaves it 4% low: the model's level lagged recent lending | Use a method that tracks the recent level or carries growth (E1, S1 or C1). None is distinguishable from exponential smoothing, and E1's own forecast for 2027–28 is close to flat (§6). Track counts and average size separately (§7.6) |
| LB4 | Medium | Open | No gain from the macro terms can be detected in the volume forecast (rule P4 not met; with a drift in the model the realised path lowers the error, p = 0.72, in a test with little power). Holding the path at T gives the same 12-month error. Nor is there a gain for counts (0.095 against 0.096 for E1) | A scenario difference in new volume is a model assumption. The projection uses E1 for both scenarios; §7.6 gives a range instead: each 10% of new lending is 3.9% of the 2028-12 balance |
| LB5 | Medium | Open | The schedule understates balances at charge-off: the estimated balance at charge-off is 0.56 of the gross charge-off amount. A term revised after default and loans that stop amortising before charge-off both fit | Read the charge-off exit ratios of §3 with caution. The two readings cannot be separated without the original term or recorded balances (credit-loss L1, L8) |
| LB6 | Medium | Open | Charge-offs of loans disbursed after T are over-forecast: counts 1.6–6.8 times with M1 outside the 2019 and 2020 origins; dollars 2.1 and 2.8 times at the median with the best candidate | Do not use the new-loan part of the charge-off forecast. The last window's recorded charge-offs of new loans, carried forward, are closer at 7 of 7 origins. New loans are 0.2–1.0% of recorded 24-month charge-off dollars, but the forecast error can be large against the total ($250m, 27% of recorded charge-off dollars at 2019-12) |
| LB7 | Medium | Info | At 2009-12 every hazard model forecasts more than twice the recorded exits, and the balance is at 0.82 even with recorded volume | Hazards fitted on four years of data are not reliable for runoff (compare credit-loss L10) |
| LB8 | Medium | Info | The plan's completeness rule fires on ordinary noise (9 of 24 months below 0.97 in 2022–2023). D1 replaced it before any forecast was scored, and it decides rule P2: under the rule as written the 2023-12 origin cannot be scored and P2 is 5 of 7, not met | D1: three-month ratio, threshold from the reference period; last complete month 2026-08. The rules are reported under both (§2) |
| LB9 | Low | Info | Balances are estimated from a level-payment schedule on both sides; the tests concern exits and inflow, not amortisation | Needs balance data (credit-loss L8). The assumed rate moves the ratios by 0.012 or less |
| LB10 | Medium | Open | The direction of the projected balance under stress depends on assumptions the back-tests do not support: higher than the baseline with the same volume (payoffs slow), lower with V2's volume | Do not read the scenario difference in the balance as a result. Neither the payoff response nor the volume response to a scenario is validated (§3, §6) |
| LB11 | Medium | Info | The evidence of §7 comes from origins that overlap the development windows, from choices that were near ties, and from more runs than specified | Read §7 as a description that says where to look next, not as a test passed |
| LB12 | Medium | Info | The remaining-balance and recorded-volume results are loose tests of the hazards: exits are 14–40% of the remaining balance, and a run rate given the recorded amortisation gives 8 of 8 origins within 10% against 7 of 8 for M1; from history alone it gives 7 of 7, as M1 does | Give the hazards no credit for the balance; judge runoff on exit dollars (LB2) |
| LB13 | Info | Info | A forecast of new lending and of the balance to 2028-12 was frozen on 2026-12-02: $139.1bn at 2028-12 with the hazards and C1, $133.5bn with E1, $145.0bn on the trend | Score at each quarterly SBA release against the bands of §7.6; a method outside its band twice in a row is refitted. Until then the 25 of 29 describes origins already seen |
| LB14 | Medium | Open | The interval taken from the 29 past errors does not hold on later origins: recomputed from closed windows only, it contains the recorded balance at 8 of 16 origins from 2016-06, where about 13 would be expected. The under-forecast was 7% at origins to 2015 and 3% after | Read the 10%–90% points beside the forecast as the spread of past errors, not as a probability. The frozen forecast will add errors on dates not yet seen (§7.7) |
| LB15 | Medium | Open | Going into 2008–09 recorded new lending was about 70% of a forecast that follows recent lending (counts 60%), and 1.5 to 1.6 times the forecast after the troughs of 2009 and 2020. State unemployment explains counts in sample (about −5% per point) and does not improve a forecast, even with the realised path | No modelled response of new lending to a scenario. For stress, take new lending from the recorded range and state it (§7.7) |
| LB16 | Low | Info | The two-in-a-row rule flags late for the balance: median first flag at 15 months for the recommended combination, and 3 of 10 misses of the registered combination before the 24-month release | Watch the new-loan dollar and count scores, which flag within 12 months; the frozen rule is not changed (§7.7) |
| LB17 | Medium | Info | The registered hazard M1 over-forecasts 24-month charge-off dollars of the book by 2.2 times on average over 29 origins. M1v's forecast ÷ recorded averages 1.02 (0.85 with dollars summed), with recorded dollars 0.58 to 2.38 times its forecast | Use M1v for the dollar figure ($1.92bn over nine quarters) with its range; it does no better than carrying the last two years forward (§7.7; credit-loss study) |

## 9. Use limits and limitations

- **Disposition.** Research and benchmark use only. Three of four registered rules were not met, and the fourth (P2)
  only under deviation D1. No combination of
  runoff and volume model is shown to forecast the balance under a rule fixed before its results were seen.
- **What to use for a two-year balance.** The registered hazards for runoff with new lending from C1 (the mean of
  exponential smoothing and the drift model), read beside the trend in the book balance. Each is within 10% at 25
  of 29 origins, all of which had been seen when the combination was put together (§7.6); at the one origin scored
  afterwards the combination is at 0.944 and the trend at 0.918 (0.931 on the target's definition; §7.7). Expect it to be low: by 5% on average, with
  recorded ÷ forecast between 0.96 and 1.16 at the 10% and 90% points at 24 months. The forecast frozen on
  2026-12-02 is the test on dates not yet seen.
- **Under stress.** New lending as a stated range, not a modelled response: about 70% of the forecast going into a
  downturn like 2008–09, and up to 1.5 times after the trough (§7.7).
- **Loss dollars over two years.** The volume forecast can be left out (loans not yet made are 0.2–1.0% of recorded
  charge-off dollars). Use hazard M1v for the dollar figure and give its range; M1 is twice too high on average.
- **Supported, as description.** A 24-month balance forecast for this programme depends more on the volume assumption
  than on the runoff model: the balance error is close to the volume error times the new-loan share. The remaining
  balance of an existing book was within 10% at every origin except 2009-12 (seven of the eight registered origins,
  the seven even-year Decembers and the fourteen Junes), but a run rate does as well at the registered origins, so
  this describes the measure more than the model (LB12). No rule was registered for it. A trend in the book balance
  alone forecast the total balance about as well as the best registered combination (§5), and at least as well
  as the hazards with C1 over all 29 origins (§7.6).
- **Not supported.** Forecasts of exit or payoff dollars; the charge-off dollars of loans not yet on the book; any
  response of new-loan volume to a macro scenario or to unemployment, for forecasting; the 10%–90% points as a
  probability statement; the direction or size of a scenario difference in the balance;
  the registered volume model for a level forecast.
- **Not tested.** Revolving lines, recorded balances, draws, delinquency and recoveries are not in the data. Volume
  is modelled for the programme as a whole, not for a lender. Macro inputs are today's revised values, not the
  values known at each origin.
- **Data window.** Eight non-overlapping 24-month windows, one of which (from 2019-12) contains the payment relief
  and the fee waivers of 2020–2021. Programme rules changed inside several windows, and no forecast uses them. With eight origins, a count inside a
  band can turn on one borderline case.
- **Projection.** The 2026-10 to 2028-12 figures are scenario-conditional and use a volume benchmark chosen by the
  plan's fall-back rule, whose volume is close to flat and below the latest 12 months. They are not forecasts of the
  programme and not a lender's exposure.

## Reproduce

Everything runs from public data. The credit-loss study comes first (`scripts/00_download_sba.sh`, then its scripts
40–48), because this study reads its loan table, its settings and its backtest. `statsforecast` is needed for E1.

| Step | Script | Writes (`reports/p4/`) | Stops if |
|---|---|---|---|
| 1 | `60_p4_build.py` | `plan_hash.json`, `volume_monthly.csv`, `recording_check.csv`, `recording_check.json` | the plan text differs from its recorded hash (every script 60–65 checks this) |
| 2 | `61_p4_runoff.py` | `runoff.csv`, `runoff_monthly.csv`, `runoff_checks.csv` | the book or its 24-month charge-off forecast differs from `reports/p3/r4_backtest_rolling_v2.csv` by more than 10⁻⁶ |
| 3 | `61b_p4_runoff_diagnostic.py` | `runoff_by_maturity.csv` | |
| 4 | `62_p4_volume.py` | `volume_scores.csv`, `volume_us_by_origin.csv`, `volume_dec_origins.csv`, `volume_rmsse.csv`, `volume_rules.json`, `volume_fit_log.csv` (one row per fit; not published) | a 24-month window runs past the last complete month |
| 5 | `63_p4_book.py` | `book.csv`, `book_rules.json`, `book_checks.csv` | the book's loans differ from Part 1's |
| 6 | `64_p4_projection.py` | `projection_monthly.csv`, `projection_summary.csv`, `projection_volume.csv`, `projection_volume_fit_log.csv`, `projection_checks.csv` | the book is not 232,292 loans, or its first 12 months differ from `reports/p3/cecl_paths.csv` by more than 10⁻⁶ |
| 7 | `65_p4_rules.py` | `rules_summary.json` | |
| 8 | `66_p4_fit_log_summary.py` | `volume_fit_summary.csv`, here and in `reports/p4x/` (after step 4 and after `71`) | |

The work of §7, in the order it was run (outputs in `reports/p4x/`): `70_p4x_runoff.py dev`,
`71_p4x_volume.py fit`, the round 1 choice (`choice.json`), `70_p4x_runoff.py check`, `71_p4x_volume.py check`,
`72_p4x_book.py`; then `73_p4x_runoff2.py dev`, `73b_p4x_choice2.py`, `73_p4x_runoff2.py check`, `74_p4x_book2.py`;
then, for §7.6, `75_p4x_volume3.py`, `76_p4x_book3.py`, `77_p4x_parts3.py` and `78_p4x_forward.py`; then, for §7.7,
`79_p4x_origins4.py`, `82_p4x_stress4.py`, `80_p4x_monitor4.py`, `78_p4x_forward.py walk` and `81_p4x_score.py`; and
`83_p4x_trend_definition.py`, which reads the tables of `79` and stops if it does not reproduce their trend rows. `75`,
`76` and `79` stop if they do not reproduce the published scores they share with earlier runs; `78` stops if it does
not reproduce the registered projection for E1, and has no option to overwrite a frozen forecast; `81` stops if a
frozen file does not match its recorded hash or if its scoring functions do not reproduce the recorded side of the
2024-06 back-test. To score a later SBA file: point scripts 40 and 60, which read the file of 2026-09-30, at the new file and its last month, in a separate working folder so that the registered tables in `reports/p4/` are not overwritten, then run `81_p4x_score.py --release YYYY-MM-DD`. The data date sits in three places that have to change together: the file name in `40_p3_build.py` and `60_p4_build.py` (`asof_260930`), the last month `W1` in `src/mval/p3.py`, and the charge-off date cap in `40_p3_build.py` (`DATE '2026-09-30'`). If the new file revises the history recorded at 2024-06, `81` stops and the revision has to be documented before scoring. Its check asks for agreement to nine decimal places, and SBA revises loan records between releases, so the stop should be expected at the first release: the size of the revision is then recorded in `docs/loan_book_followup_record.md` before any score is written. The rule counts quarter-ends: two in a row outside a band flag a refit, which is then done and documented by hand.
`71` stops if it does not reproduce the registered 12-month scores, `72` if the registered combination does not
reproduce `reports/p4/book.csv`, and `73b` refuses to run once a check file exists. Shared code:
`src/mval/p4.py` (hierarchy, reconciliation, Diebold–Mariano test, plan hash), `src/mval/p4book.py` (the monthly
projection with balances), `src/mval/p4x.py` (the logit designs of §7) and `src/mval/p4score.py` (the bands, the
two-in-a-row rule and the recorded side used in scoring).

Tests on simulated inputs, no data needed (`tests/test_loan_book_units.py`): the hierarchy covers every state once;
reconciled forecasts add up under both reconciliations and MinT leaves coherent forecasts unchanged; the
Diebold–Mariano statistic; the balance arithmetic and the stock-flow identity. `tests/test_volume_no_lookahead.py`
at three origin–series pairs overwrites every month after T with noise and checks that the forecasts, in-sample errors and scales at T do not
change; it needs the working volume table and is skipped without it. The aggregate tables behind the reported
results are in `reports/p4/` and `reports/p4x/`; they carry no borrower or lender names.
