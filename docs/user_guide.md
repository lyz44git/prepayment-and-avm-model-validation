# Using the forecasts: a guide for readers who do not build models

This page is for someone who has to use a number from these studies, or decide whether to, and does not need the
statistics. For each model it says what the model gives, how far off it has been, and what to check before relying
on it. The evidence is in the four reports; the links lead to the sections behind each statement.

The data are public SBA loan records and licensed property records. They are not a bank's portfolio, so the numbers
show how such models behave and what to ask of them. They are not estimates for any lender.

## How to read the numbers

- **Forecast ÷ recorded** (also written predicted ÷ actual). 1.00 is exact. 1.25 means the forecast was a quarter
  too high. 0.80 means it was a fifth too low.
- **Origin.** A past date at which the model is run as if that date were today, so that its forecast can be set
  against what happened next.
- **Band.** How far from 1.00 still counts as acceptable. It is fixed before the comparison: 10% either side for the balance and 25% for new lending. The back-tests of loss dollars also used 25%, but loss dollars are not among the quarterly scores.
- **Range.** Where a range is given, it is the spread of the model's past errors or the spread across models. It
  is not a probability. On past data the range for the balance held the outcome at 8 of 16 later dates, about half
  the time, where a range of that kind should hold four in five.

## What each model gives

| If you need | Use | How far off it has been | Do not use it for |
|---|---|---|---|
| A lifetime loss on small-business loans | A range across three models: 3.5% to 4.5% of balance under the Fed baseline ([report, §9](credit_loss_cecl_validation.md#9-lifetime-expected-loss-at-2026-09-30)) | The first model predicted 2.8 write-offs for each one recorded from 2020 to 2026. The choice among revised models moves the figure by a point; the Fed's severe scenario moves it by about half a point or less | A single number; a forecast for the next two years; a statement about one bank's loans |
| The size of the SBA book at the end of 2028: the estimated balance of the study's 7(a) term loans, with new lending counted at the approved amount in the month of first disbursement | $139.1bn at the end of 2028, 27 months after the last full data (2026-09; $137.9bn at 24 months), with $134bn to $161bn from past 24-month errors ([report, §7](loan_book_size_validation.md#7-after-the-registered-results)) | Within 10% at 25 of 29 past dates and 5% low on average. Furthest off after 2009 and 2020, when lending recovered sharply | The effect of a downturn on lending. Read the stated range for that: going into 2008–09, lending was about 70% of a forecast of this kind |
| Loss dollars on that book to the end of 2028 | $1.92bn over the nine quarters to the end of 2028, from the loss model with approval-era effects, chosen after its past errors were seen | Past 24-month errors on the book at each origin, applied to this figure, give $1.1bn to $4.6bn, a rough guide. Carrying the last two years forward did as well | A budget figure with a narrow margin |
| How often homes sell or take a new first mortgage | The forecast of home sales, and the ranking of homes by how likely they are to sell or take a new mortgage. The homes need not have a mortgage, so loan payoffs themselves are not observed ([report, §5](prepayment_model_development_and_validation.md#5-results)) | Sales: 1.04 predicted for each one recorded. New first mortgages: under-predicted by 30% | New mortgages and refinancing; mortgage rates outside 5.22% to 7.62%, the range the model has seen; a fall in house prices |
| A check on a vendor's home value | The challenger blend, in the states it was trained on ([report, §4](avm_champion_challenger_validation.md#4-results)) | Median error 11.4% on later sales, against 16.3% for the best usable vendor value. In nine states it had not seen, no better than the vendor | Approving a value; states outside its training; treating either vendor field as a benchmark |

## What to check each quarter

1. **Score the frozen forecast.** When SBA publishes a new loan file, `python scripts/81_p4x_score.py --release YYYY-MM-DD` compares the forecast frozen on 2026-12-02 with what was recorded: new lending in dollars, the number of loans, their average size, and the balance. This is not yet one step: the build scripts (40 and 60) read the file of 2026-09-30 and have to be pointed at the new file and its last month, in a separate working folder so that the registered tables are not overwritten, and the scoring script stops if the new file revises the history it checks at 2024-06. The data date sits in three places that have to change together: the file name in `scripts/40_p3_build.py` and `scripts/60_p4_build.py`, the last month `W1` in `src/mval/p3.py`, and the charge-off date cap in `scripts/40_p3_build.py`. The check at 2024-06 asks for agreement to nine decimal places and SBA revises loan records between releases, so expect the stop at the first release; the size of the revision is recorded in `docs/loan_book_followup_record.md` before any score is written.
2. **Apply the rule.** One quarter-end outside its band is noted. Two quarter-ends in a row call for a documented refit; the script flags it and does not refit. The frozen
   numbers are never edited; a new forecast gets a new date and is scored from there.
3. **Expect the warning to come late.** Replayed on past data, the rule caught each of the four misses of the
   balance before the two-year mark, at a median of 15 months. The checks on new lending warned within a year.
4. **Watch outcomes, not only inputs.** In the loss study a check of predicted against recorded write-offs fired
   before five of six misses, and a statistic that watches the inputs fired before two. In the valuation study the error rose from 11.1% to 12.9% over 14 months, with dips, while the PSI of the predictions and of the stable inputs stayed at or below 0.012.

## Five questions before using a number

1. Is my use in the "Use" column or in the "Do not use it for" column?
2. Has something changed that the model has no variable for? Several of the large misses in these studies came with a relief programme that made borrowers' payments, a change in loan limits or fees, or a sharp move in rates. For the new-mortgage shortfall and the valuation errors the cause is not known.
3. What did the latest check against outcomes show?
4. Am I reading a range as a probability?
5. Which open findings touch this number? The logs list them with their status:
   [credit loss](credit_loss_cecl_validation.md#12-findings-log),
   [loan book](loan_book_size_validation.md#8-findings-log),
   [prepayment](prepayment_model_development_and_validation.md#7-findings-log),
   [valuation](avm_champion_challenger_validation.md#8-findings-log-and-use-limits).

## When to go back to the modeller

- A flag two quarters running.
- A change of policy that alters borrowers' payments or the terms of new loans.
- A use that is not in the table above.
- A decision that depends on the middle of a range and not on the range.
