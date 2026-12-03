# Loan-book study: round 4 (specified 2026-12-02, before any of it was run)

Round 3 ended with a recommended combination (the credit-loss hazards with C1 for new lending), a tie with the
balance's own trend, and a forecast frozen for scoring. A reader who builds such forecasts would ask what is still
missing: the result for the drift model alone, the accuracy by processing group, the bias and an interval, whether
the scoring rule would have caught the misses of the past, an origin that no round has scored, what happened to
these forecasts going into a downturn, and which number to use for loss dollars. This file fixes how each is
answered before anything is run. Nothing in `reports/p4` and no frozen number is changed.

## Known before this file was written

- With the drift model alone (S1) for volume, the balance is inside 0.90–1.10 at 7, 7 and 13 origins of the three
  sets, 27 of 29 (rounds 1 and 2, `reports/p4x/book.csv`, `r2_book_check.csv`); C1 and the trend are at 25. S1 was
  not the choice of round 1, which was made on the 12-month volume error (0.126 against 0.113 for C1).
- With C1 the mean of forecast ÷ recorded over the 29 origins is 0.952; recorded ÷ forecast has its 5% and 95%
  points at 0.95 and 1.18 (0.93 and 1.18 for the trend).
- By processing group only the registered run has results (`reports/p4/book.csv`): with V2a the balance is inside
  the band at 6, 3 and 7 of 8 origins for Express, Preferred and Standard/other.
- The registered projection gives $3.03bn of charge-offs over nine quarters with hazard M1 and $1.92bn with M1v.
- The 24-month new-loan dollars at 2020-06 were 0.49–0.65 of recorded for every method (round 3).
- No origin after 2023-12 has been scored. No volume origin before 2009-12 has been scored.

## Part A. The balance table completed

The run of round 3 (script 76) is repeated with the same models and volume forecasts, keeping the balance at each
quarter-end T+3 … T+24 and by processing group (Express, Preferred, Standard/other). Added to the table: the hazards
with S1; mean forecast ÷ recorded for every method; origins inside 0.90–1.10 by processing group for V2a, E1, S1,
C1, recorded volume, the trend and no change (the trend and no change computed on the group's own book balance).
The run must reproduce the US ratios of round 3 at T+24.

No choice is changed by Part A. C1 stays the volume method because it was chosen before any balance was seen; the
result for S1 is reported beside it.

## Part B. An interval from the back-test

For the hazards with C1 and for the trend, at each horizon h = 3, 6, …, 24 months: the 10%, 50% and 90% points and
the range of recorded ÷ forecast over the 29 origins. Check on later origins: for each origin from 2016-06 on, the
10%–90% interval computed only from origins whose 24-month window had closed by that origin, and whether the
recorded balance at T+24 fell inside it. The interval is then attached to the frozen forecast (the 24-month points
are used for 2028-09 and 2028-12). The origins overlap, so the interval describes past errors; it is not a
confidence statement.

## Part C. Would the scoring rule have caught the past misses?

The rule frozen in round 3 (outside the band at two releases in a row) is replayed at the 29 origins, one release
per quarter: cumulative new-loan dollars for V2a, E1, S1, C1 and K2, cumulative counts (E1) and the average size
(K2), band 0.75–1.25; the balance for the hazards with V2a, E1, S1 and C1 and for the trend pro rata, band
0.90–1.10. For each method: origins flagged, the quarter of the first flag, and a cross-table against the outcome
at T+24 (outside the band or inside). The frozen rule is not changed whatever this shows; a weakness is recorded as
a finding.

## Part D. One origin no round has scored

2024-06 is the next origin on the half-yearly grid; its 24-month window ends at 2026-06, inside the complete
months. Hazards are fitted on data to 2024-06 as in script 73 and volume as in scripts 62 and 71; the realised
macro path is used, as at every back-test origin. Reported for every method of Part A, at each quarter and at T+24,
whatever it shows. Its window overlaps those of 2022-12 to 2023-12, and the monthly data to 2026-08 have been seen
in total, so it is one further origin and not an independent test.

## Part E. Scoring of the frozen forecast

One scoring function serves the replay of Parts C and D and a script that scores the frozen forecast against a
later SBA file (months that pass the completeness check of deviation D1), appending to `forward_scores.csv`. The
freeze script loses its option to overwrite a frozen forecast. Run now, the scoring script must find no complete
month after 2026-08 and write nothing.

## Part F. New lending going into a downturn

1. **Earlier origins.** E1, S1 and C1 for dollars and E1 for counts at the twelve quarter-ends 2006-12 to 2009-09,
   fitted as registered (40 series, MinT) on data from 2001: 12- and 24-month US forecast ÷ recorded. Beside them
   the origins 2018-06 to 2020-06 from the registered run. These say how far recorded lending moved away from a
   forecast that follows recent lending when a downturn began.
2. **A state panel.** Quarterly counts of loans by state and the state unemployment rate, 2001Q1 to 2026Q2, for the
   34 states whose unemployment series are on file from the credit-loss study (their share of loans is reported).
   Four-quarter change in log counts on the four-quarter change in the unemployment rate, same quarter and four
   quarters earlier, with state effects, with and without quarter effects; standard errors clustered by state, and
   by state and quarter without quarter effects.
3. **Out of sample.** At each December origin 2006 to 2023: the coefficient estimated on quarters to T (state
   effects only), applied to the realised change in each state's unemployment rate over the next four quarters, as
   an adjustment to an exponential-smoothing forecast of the state's count; 12-month absolute log error against the
   unadjusted forecast, over all origins and at the origins 2007, 2008 and 2019.

**Rule.** The elasticity is used for a scenario range only if the coefficient has the same sign with and without
quarter effects, its 95% interval excludes zero in both, and the adjusted forecast has the lower error both at the
three downturn origins and over all origins. Otherwise the report says that no response to unemployment could be
established, and the range for stress is the one recorded in step 1.

## Part G. The frozen forecast as a walk

The frozen C1 forecast is recomputed from the code and must reproduce the frozen balances; its change from 2026-09
to 2028-12 is then written as new lending less payoffs, charge-offs (at balance) and scheduled repayment.

## Part H. Loss dollars over two years: which forecast

From tables already published, at the 29 origins: recorded charge-off dollars of the book over 24 months against
the forecasts of M1 and M1v (`r2_runoff_*.csv`) and against the charge-off dollars recorded over the previous 24
months (carried forward). Mean absolute log error, mean ratio and origins inside 0.75–1.25. The one with the lowest
error is the one the report recommends for the nine-quarter figure, with the 10%–90% points of recorded ÷ forecast
beside it. If the carried-forward figure has the lowest error the report says so.
