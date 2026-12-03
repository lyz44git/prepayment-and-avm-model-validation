# Loan-book study: round 3 (specified 2026-12-02, before any of it was run)

Rounds 1 and 2 (docs/loan_book_followup_round1.md, loan_book_followup_round2.md, loan_book_followup_record.md) showed that
the balance two years ahead is inside the band at most origins once the volume forecast carries growth. They did
not say where the growth is, they compared the candidates with no forecast from history alone on the same origins,
and they left no forecast on record for dates still to come. This file fixes round 3 before any of it is run.

Every origin has now been seen: the eight registered Decembers, the seven even-year Decembers and the fourteen June
origins. Nothing below is a test on unseen data. The test on unseen data is Part E, a forecast frozen now and scored
as SBA publishes later quarters.

## Known before this file was written

- New-loan counts and dollars by calendar year (reports/p4/volume_monthly.csv): counts fell 30%, 21% and 20% in 2008,
  2009 and 2020; the average loan size rose 21% and 36% in 2010 and 2011 and 18% and 20% in 2020 and 2021, and fell
  in 2022 to 2024.
- The registered count forecasts (reports/p4/volume_scores.csv, volume_us_by_origin.csv): all five methods are close
  to unbiased at 12 months (mean forecast ÷ recorded 0.97–1.03 over 57 origins). The macro model on the realised
  path has an error of 0.095 against 0.096 for exponential smoothing (Diebold–Mariano p = 0.94) and a larger one at
  24 months (0.135 against 0.080). The macro terms give no measurable gain for counts either, so no count model
  with macro terms is proposed here.
- The balance results of rounds 1 and 2, and the balance trend of the report (§5) at seven origins.

## Part A. Volume as counts times loan size

Dollars for cell c (processing group g, census division d) in month T+j, j = 1..24:

    dollars(c, T+j) = count forecast(c, T+j) × size(g, T+j)

- **Counts:** the registered exponential-smoothing forecasts of counts (E1, reconciled as adopted), taken from the
  registered run. No model is fitted.
- **Size at the origin:** s(g, T) = dollars ÷ count of group g over months T−11..T. Size is taken by processing
  group because the groups have different size limits; the divisions within a group share it.

| Code | Size after the origin |
|---|---|
| K0 | held at s(g, T) |
| K1 | s(g, T) growing at the rate of its last 24 months: log growth per year = ln(s(g, T) ÷ s(g, T−24)) ÷ 2 |
| K2 | s(g, T) growing at its rate since the start of the series: ln(s(g, T) ÷ s(g, 2001-12)) ÷ years between the two |

Scores, US dollars: mean absolute log error, mean forecast ÷ recorded and share below recorded for 12-month totals
at the 57 quarter-end origins; the same for 24-month totals on each origin set (eight, seven, fourteen). The count
and size parts are scored separately.

**Choice.** The K with the lowest 12-month error. It replaces C1 (the choice of round 1) as the volume method only
if its 12-month error is not above C1's and its 24-month error is not above C1's on each of the three origin sets.
Otherwise C1 stays, and the split into counts and size is kept as a description and for monitoring (Part E).

## Part B. One table for the balance, with forecasts from history alone

Balance at T+24 at all 29 origins in one script, assembled as in scripts/63_p4_book.py and 74_p4x_book2.py (payoff
hazard B and charge-off hazard M1 as registered, realised macro path). Volume: V2a (registered), E1, C1, the chosen
K, and recorded volume. The script must reproduce the published ratios of rounds 1 and 2 for the combinations they
share.

Beside them, from history alone:

- **Trend:** the book balance at T plus its change over the previous 24 months.
- **No change:** the book balance at T.

Both use the estimated balance of the loans on the book, the same quantity as the recorded side of the forecasts.
Band 0.90–1.10. For each method: origins inside the band and mean absolute log error, by origin set and over all
29. The origins overlap, so the 29 are not 29 independent results.

**What is called the recommended method.** The combination of the registered hazards with the volume method chosen
in Part A, if on all 29 origins it is inside the band at least as often as the trend. If it is not, the report says
that the trend is the better forecast of the balance, and the model is kept for what the trend cannot give: the
split into runoff and new lending, and by processing group.

## Part C. Where the volume error matters

From reports/p4/book.csv, no new run: the 24-month charge-off dollars with the forecast and with the recorded
volume, and the share of recorded charge-off dollars that comes from loans made after the origin.

## Part D. Sensitivity of the projected balance to new lending

No model. The 2028-12 balance of the registered projection, with new lending scaled by 0.7, 0.8, 0.9, 1.1 and 1.2,
beside the changes recorded in 2007–2009 and 2019–2021. This replaces a modelled scenario response of volume, which
the back-tests do not support.

## Part E. Forecast frozen for later scoring

Origin: the last complete disbursement month, 2026-08, and the book at 2026-09, as in the registered projection.
Frozen now: monthly US new-loan counts, average size and dollars to 2028-12 by processing group with the volume
method of Part A, with E1 and C1 beside it; the balance at each quarter-end to 2028-12 with the registered hazards
under the Fed baseline; the trend and the no-change balance.

Scoring, at each quarterly release of the SBA file, on months that pass the completeness check of the deviation
note: cumulative forecast ÷ recorded new-loan dollars since 2026-09 (band 0.75–1.25), the same for counts and for
average size, and forecast ÷ recorded balance (band 0.90–1.10). A method outside its band at two releases in a row
is refitted and the change is recorded. Scores are appended to the table; no frozen number is edited.
