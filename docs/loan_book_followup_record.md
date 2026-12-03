# Loan-book study: exploration record (2026-12-02)

Candidates, choice rule and check set: `docs/loan_book_followup_round1.md` (written before any candidate was run and
not edited since the first run). Code: `scripts/70_p4x_runoff.py`, `71_p4x_volume.py`, `72_p4x_book.py`. Outputs:
`reports/p4x/`. The registered rules and `reports/p4/` are unchanged; everything here was specified after the
registered results had been seen.

## Results

Development = the eight registered December origins. Check = the seven even-year Decembers 2010-2022.

**Volume, US dollars** (`volume_dev.csv`, `volume_check.csv`). Mean absolute log error.

| Method | 12 months, 57 origins | 24 months, development | 24 months, check | Below recorded, 12 months |
|---|---|---|---|---|
| V2a, registered (realised macro) | 0.158 | 0.192 | 0.224 | 91% |
| S0: V2 without macro terms | 0.168 | 0.219 | 0.242 | 96% |
| S1: S0 with drift | 0.126 | 0.125 | 0.152 | 61% |
| V3a: V2 with drift, realised macro (not eligible) | 0.121 | 0.114 | 0.132 | 60% |
| V3b: V2 with drift, macro held at T | 0.144 | 0.155 | 0.171 | 61% |
| E1: exponential smoothing, registered benchmark | 0.115 | 0.151 | 0.148 | 56% |
| C1: mean of E1 and S1 (chosen) | 0.113 | 0.135 | 0.148 | 61% |

- The registered model missed because it had no growth term, not because of its macro terms: removing the macro
  terms leaves the error where it was (S0), adding a drift removes most of it (S1).
- With the drift in, the realised macro path lowers the error a little (V3a against S1, Diebold-Mariano p = 0.72 at
  12 months); the macro path held at T raises it. C1 and E1 are tied on the check set and not distinguishable at 12
  months (p = 0.84). No candidate beats exponential smoothing.

**Balance at T+24** (`book.csv`; charge-off hazard M1, realised macro). Origins within 0.90-1.10, mean absolute log error.

| Payoff | Volume | Development (8) | Check (7) |
|---|---|---|---|
| B, registered | V2a, registered | 4, 0.113 | 5, 0.096 |
| B | E1 | 5, 0.095 | 6, 0.060 |
| B | S1 | 7, 0.085 | 7, 0.063 |
| B | C1 | 7, 0.089 | 6, 0.060 |
| RC | C1 (the pair of chosen candidates) | 6, 0.066 | 5, 0.073 |
| B | recorded volume | 7, 0.050 | 7, 0.028 |

**Exit dollars of the book, 24 months** (`runoff_dev.csv`, `runoff_check.csv`; charge-off hazard M1). Origins within
0.85-1.15, mean absolute log error.

| Payoff | Development (8) | Check (7) |
|---|---|---|
| B, registered | 2, 0.288 | 4, 0.180 |
| RC: trailing 12-month factor (chosen) | 3, 0.228 | 5, 0.144 |
| R0 run rate, registered benchmark | 2, 0.230 | 2, 0.208 |
| IA / NM / AW | 4, 0.274 / 2, 0.279 / 2, 0.284 | 4, 0.153 / 4, 0.181 / 4, 0.182 |

- RC lowers the exit-dollar error on both sets and is ahead of the run rate on the check set, but reaches neither
  6 of 8 nor its equivalent, and it does not help the balance (check: worse than B for every volume source). It
  over-corrects at turning points (2011-12: 0.83; 2022-12: 1.60).
- With charge-off exits counted in charge-off dollars, B is within the band at 4 of 8 development origins (registered
  measure: 2) and 3 of 7 check origins (registered measure: 4).
- Remaining balance of the book at T+24 with B: within 0.90-1.10 at 7 of 8 and 7 of 7.

**Charge-offs of loans disbursed in T+1..T+24, counts** (`chargeoff_age_*.csv`). Forecast / recorded.

| Hazard | Development, range | Check, range | Mean abs log, development / check |
|---|---|---|---|
| M1, registered | 2.3-5.6, and 34.7 at 2019-12 | 1.8-6.8 | 1.47 / 1.41 |
| M1v (chosen on new loans only) | 0.7-3.4, and 7.7 at 2019-12 | 0.4-3.6 | 0.73 / 0.79 |
| M1a: M1 with trailing factor by age band | 0.6-3.8, and 17.7 at 2019-12 | 0.5-4.8 | 0.86 / 0.78 |

In dollars the forecast stays 1-25 times recorded with M1v on the check set: severity times gross approval overstates
the size of the young loans that are charged off. Not solved.

## Departures from the candidates file, and checks of the scripts

A separate check of the three scripts found no outcome dated after T in any forecast, factor, fit or template
(beyond the realised macro path and the recorded term, both documented), and re-derived the tables above from the
CSVs. It raised the following, recorded here as is.

1. **Charge-off choice.** The candidates file names the population as the book and the new loans, up to 24 months
   old. The choice recorded before the check (`choice.json`) scored new loans only and picked M1v (0.728). On book
   and new loans up to 24 months old the lowest is M1va (0.607, M1v 0.625). On the check set the order is M1a, M1v,
   M1va on new loans and M1v, M1va, M1a on both. The three are not distinguishable; all halve M1's error.
2. **The volume check set is weaker than the file says.** The 57 quarter-end origins used for the choice include the
   seven even-year Decembers, so the first 12 months of each 24-month check window entered the choice. Dropping
   them from the choice (50 origins) still gives C1.
3. **Book balance (`72_p4x_book.py`) was not in the candidates file.** It was written after the volume check table
   existed, runs development and check origins in one pass, and includes S1, which was not the chosen volume
   method. Its table is descriptive. The pair fixed in advance is RC + C1.
4. **Script 70 was edited between the development and the check run** to save the fitted models
   (`data_work/p4x/models_T*.pkl`); the development numbers were re-derived with the current code in that check.
5. **The check runs print every candidate**, not only the chosen ones. The payoff choice is a near tie (RC 0.22811,
   RCg 0.22816, run rate 0.22990).
6. **Not in the candidates file:** trailing factors are estimated on the non-hold-out states and applied to the
   whole book; the 0.25 cap binds twice on the check set (charge-off factor, ages 1-24, 2016-12 and 2022-12); the
   SARIMA candidates are refitted without the AR term when the first fit does not converge.
7. **Wording in the candidates file.** Item 4 ("8-17 times", "2-10 times") leaves out 2019-12 (108 and 26 times) and
   M1v at 2009-12 (11.5). Item 2's 0.59 is over all charged-off loans in the window; over the charge-offs of the
   eight books within 24 months it is 0.56.
8. **The recorded term** enters the forecast balances (start-of-month balance in exit dollars, remaining balance,
   the payoff factor's weights), not any hazard. For loans charged off after T it reflects revisions made after T;
   the size of the effect cannot be measured because the original term is not in the data.

## What this supports

- A registered-style rule on the balance at T+24 would be met with a volume model that carries growth (S1 or C1 with
  the registered payoff hazard: 7 of 8 and 6-7 of 7). The 7 of 8 is on the origins the candidates were designed on; on
  the even-year Decembers the registered combination already gives 5 of 7. This is a finding of the exploration, not
  a registered result.
- Macro terms do not improve the volume forecast once growth is in the model.
- Exit dollars and the charge-offs of young loans remain open.

# Round 2 (2026-12-02)

Specification, written before the runs: `docs/loan_book_followup_round2.md`. Code: `src/mval/p4x.py`,
`scripts/73_p4x_runoff2.py`, `73b_p4x_choice2.py`, `74_p4x_book2.py`. Outputs: `reports/p4x/r2_*`. Development = the
fifteen December origins 2009-2023. Check = the fourteen June origins 2010-2023. The registered share of origins,
6 of 8, is 11 of 14 on the check set.

## Results at the check origins

| Quantity, band | Method | Within band (of 14) | Mean absolute log error | Meets 11 |
|---|---|---|---|---|
| Exit dollars of the book, 0.85-1.15 | B, registered | 8 | 0.173 | no |
| | CRAh, chosen | 9 | 0.126 | no |
| | RC, round 1 | 7 | 0.156 | no |
| | R0 run rate | 6 | 0.186 | no |
| New-loan dollars, 24 months, 0.75-1.25 | V2a, registered | 11 | 0.206 | yes |
| | E1 | 13 | 0.143 | yes |
| | S1 | 14 | 0.144 | yes |
| | C1 | 13 | 0.126 | yes |
| Balance at T+24, 0.90-1.10 | B + V2a, registered | 10 | 0.094 | no |
| | B + E1 | 11 | 0.065 | yes |
| | B + S1 | 13 | 0.062 | yes |
| | B + C1 | 12 | 0.060 | yes |
| | CRAh + C1, the pair fixed in advance | 12 | 0.055 | yes |

Remaining balance of the book at T+24: within 0.90-1.10 at 14 of 14 with B and with CRAh.

Development, exit dollars, mean absolute log error (origins within the band, of 15): B 0.238 (6), ER 0.213 (7),
CR 0.229 (7), CRA 0.231 (9), RC 0.189 (8), RCh 0.189 (7), CRAh 0.185 (9), R0 0.220 (4). CRAh was recorded as the
choice before the check run (`r2_choice.json`).

**Charge-offs of the loans disbursed in T+1..T+24**, mean absolute log error of counts / dollars:

| Hazard | Development (15) | Check (14) | Check without 2019-06 and 2020-06 |
|---|---|---|---|
| M1, registered | 1.44 / 2.59 | 1.54 / 2.69 | 1.24 / 2.35 |
| M1v | 0.76 / 1.70 | 0.89 / 1.67 | 0.70 / 1.38 |
| M1vi: M1v with amount x age | 0.66 / 0.98 | 0.73 / 1.07 | 0.56 / 0.83 |

M1vi's median forecast / recorded dollars is still 2.1 (development) and 2.8 (check). At 2010-06 the mean gross
approval of the loans it expects to be charged off is $115k, against $209k under M1 and $50k recorded.

## Checks of round 2 (no look-ahead found, all numbers reproduced)

1. **The exit-dollar gain of CRAh is not broad.** It is lower than B at 9 of 14 check origins and higher at 5 (sign
   test p = 0.42). Three origins (2010-06, 2011-06, 2023-06) supply 72% of the gain. About two thirds of the gain
   comes from the half-strength trailing factor and one third from the real estate terms. On the development set
   CRAh leads RC and RCh by 0.004-0.005, and leaving out any one of the last three Decembers would have made RCh the
   choice.
2. **The June origins are interleaved with the December ones**, not independent: each June window shares 18 of its
   24 months with each neighbouring December window, and the June and neighbouring-December errors correlate at
   0.92-0.95. They are origins that were not used for the choice. The volume check is weaker still: C1 was chosen in
   round 1 on 12-month scores that include these fourteen origins.
3. **More was run at the check origins than the specification lists:** all seven payoff candidates, and ten
   payoff-volume combinations instead of five. The table above shows the specified rows.
4. **The real estate terms use the realised price path** for T+1..T+24, as the registered macro terms do; no version
   with the path held at T was run, and the coefficient is unstable (0.06-0.42 at the 2010-2019 origins, 0.77-1.30
   from 2020-06). The series is the final vintage of the Fed file.
5. In the balance assembly the trailing factor is also applied to the loans of month T and to new loans (0.35% of
   the new-loan balance at 2010-06). The factor is estimated on the non-hold-out states.
6. Band-edge cases: balance B + V2a 0.9029, 0.9041, 0.9030 and B + S1 0.90035 count as inside; volume V2a 0.749 and
   exits CRAh 1.153 as outside.

## What the two rounds support

- **Balance at T+24:** with a volume method that carries growth (E1, S1 or C1), the registered payoff hazard gives a
  balance within 10% at 11-13 of 14 June origins, 7 of 8 registered origins (S1, C1) and 6-7 of 7 even-year
  Decembers. The registered combination gives 10, 4 and 5. The change that matters is the growth term in the volume
  model.
- **Volume:** the registered model's shortfall is the missing growth term; macro terms add nothing measurable once it
  is in. No candidate is distinguishable from exponential smoothing.
- **Exit dollars:** lower error with a half-strength trailing factor, with or without real estate terms; no candidate
  reaches the registered share of origins on any set, and the gain is concentrated in a few origins.
- **Young-loan charge-offs:** counts within a factor of about 2 with M1v or M1vi outside 2019-2020; dollars still
  about twice recorded at the median with M1vi. Open.

# Round 3 (2026-12-02)

Specification, written before the runs and not edited since: `docs/loan_book_followup_round3.md`. Code:
`scripts/75_p4x_volume3.py`, `76_p4x_book3.py`, `77_p4x_parts3.py`, `78_p4x_forward.py`. Outputs: `reports/p4x/r3_*`
and `forward_*`. Every origin had been seen before this round (the eight registered Decembers, the seven even-year
Decembers, the fourteen Junes), so nothing in Parts A to D is a test on unseen data. Part E is the forecast left on
record for one.

## Part A. Volume as counts times loan size

US dollars, mean absolute log error (`r3_volume.csv`). Counts are the registered exponential-smoothing forecasts; no
model was fitted.

| Method | 12 months, 57 origins | 24 months, eight registered Decembers | seven even-year Decembers | fourteen Junes | all 29 | inside 0.75–1.25, of 29 |
|---|---|---|---|---|---|---|
| V2a, registered | 0.158 | 0.192 | 0.224 | 0.206 | 0.207 | 22 |
| E1 | 0.115 | 0.151 | 0.148 | 0.143 | 0.146 | 27 |
| S1 | 0.126 | 0.125 | 0.152 | 0.144 | 0.141 | 29 |
| C1 (choice of round 1) | 0.113 | 0.135 | 0.148 | 0.126 | 0.134 | 27 |
| K0: counts × size held | 0.120 | 0.148 | 0.156 | 0.155 | 0.153 | 27 |
| K1: counts × size at its 24-month growth | 0.123 | 0.190 | 0.101 | 0.167 | 0.157 | 25 |
| K2: counts × size at its growth since 2001 | 0.117 | 0.129 | 0.128 | 0.138 | 0.133 | 26 |

- **Choice.** K2 has the lowest 12-month error of the three (0.117), above C1's (0.113). By the rule in the
  specification C1 stays the volume method (`r3_choice.json`). At 24 months K2 is below C1 on both December sets and
  above it on the June origins. Neither K2 nor C1 nor E1 is distinguishable from the others at 12 months
  (Diebold–Mariano p = 0.77 for K2 against C1, 0.87 against E1).
- **Counts and size are each close to unbiased.** With K2 the mean forecast ÷ recorded is 0.99 for counts and 1.00
  for size at 12 months (0.97 and 1.01 at 24 months); their mean absolute log errors are 0.096 and 0.084 (0.125 and
  0.109). The dollar error comes from both in about equal parts.
- **How much the growth of loan size is worth.** Holding size at its last-12-month value (K0) leaves it at 0.97 of
  recorded at 12 months and 0.96 at 24 months. On the eight registered Decembers K0's size is 0.96 where the size
  implied by the registered model was 0.81: most of the registered shortfall is not growth missed inside the
  24-month window. The registered model takes a seasonal difference with a seasonal moving-average term and no
  constant, so its level is a weighted average of the same month in earlier years, and lending had moved on.
- **The two jumps in loan size were changes of level.** Extrapolating the growth of the last 24 months (K1) puts
  24-month dollars at 1.18 of recorded at 2011-12, 1.41 at 2021-12 and 1.33 at 2022-06. Average size rose 21% and
  36% in 2010 and 2011 and 18% and 20% in 2020 and 2021 (`r3_volume_by_year.csv`), the years of the higher loan
  limit and of the fee waivers (`docs/loan_book_programme_events.md`), and fell in 2022 to 2024. The dates coincide; no
  test of cause was run.
- **Every method misses 2020-06** (24-month dollars 0.49 to 0.65 of recorded): lending rose 66% in 2021.

## Part B. The balance at all 29 origins

Balance at T+24, payoff hazard B and charge-off hazard M1 as registered, realised macro path: origins inside
0.90–1.10, then mean absolute log error (`r3_book_summary.csv`, `r3_book.csv`). The script reproduces every published
ratio it shares with the registered run and rounds 1 and 2 (largest relative difference 2 × 10⁻¹⁶).

| Method | Eight registered Decembers | Seven even-year Decembers | Fourteen Junes | All 29 |
|---|---|---|---|---|
| Hazards + V2a, registered | 4, 0.113 | 5, 0.096 | 10, 0.094 | 19, 0.099 |
| Hazards + E1 | 5, 0.095 | 6, 0.059 | 11, 0.065 | 22, 0.072 |
| Hazards + C1 | 7, 0.089 | 6, 0.060 | 12, 0.060 | 25, 0.068 |
| Hazards + K2 | 6, 0.084 | 6, 0.059 | 12, 0.058 | 24, 0.065 |
| Hazards + recorded volume | 7, 0.050 | 7, 0.028 | 14, 0.027 | 28, 0.034 |
| Trend: book balance plus its 24-month change | 7, 0.084 | 6, 0.054 | 12, 0.055 | 25, 0.063 |
| No change: book balance at T | 2, 0.161 | 2, 0.160 | 3, 0.157 | 7, 0.159 |

- **The hazards with C1 are inside the band as often as the trend, 25 of 29.** By the rule in the specification this
  combination is the one called recommended. It is a tie, not a win: the trend has the lower error (0.063 against
  0.068), C1 is the closer of the two at 17 of 29 origins, and the difference is far from significant
  (Diebold–Mariano p = 0.50 on 29 overlapping origins).
- **Both miss after the two downturns.** The hazards with C1 are outside the band at 2009-12, 2010-06, 2020-06 and
  2020-12; the trend at 2009-12, 2010-06, 2010-12 and 2020-06. New-loan dollars rose 72% from 2009 to 2011 and 66%
  from 2020 to 2021.
- **With recorded volume the count is 28 of 29**; the one miss is 2009-12 (0.82), the runoff miss of the report.
- **The trend at the registered origins.** The report's §5 scored the trend at the seven origins that have a
  previous registered one (7 of 7, error 0.068). With the book balance 24 months before 2009-12 computed as well it
  is 7 of 8 (0.084); 2009-12 is at 0.82.

## Part C. Where the volume error matters

`r3_chargeoff_parts.csv`, from `reports/p4/book.csv`. Loans made after the origin are 0.2% to 1.0% of the charge-off
dollars recorded over the next 24 months ($3m to $13m of $0.9bn to $3.0bn). Replacing the forecast volume by the
recorded one changes the 24-month charge-off forecast by 0.9% at most. The error of that forecast is the error on
the book: from $1.3bn under to $5.8bn over. The forecast for the loans not yet made is $64m to $253m, against the
$3m to $13m recorded.

## Part D. Sensitivity of the projected balance to new lending

`r3_balance_sensitivity.csv`, from the registered projection (E1 volume, Fed baseline, M1): $133.5bn at 2028-12, of
which 39% is loans not yet made.

| New lending, 2026-09 to 2028-12 | −30% | −20% | −10% | as projected | +10% | +20% |
|---|---|---|---|---|---|---|
| Balance at 2028-12 | $117.7bn | $123.0bn | $128.2bn | $133.5bn | $138.7bn | $144.0bn |
| Change | −11.8% | −7.9% | −3.9% | | +3.9% | +7.9% |

Recorded changes in new-loan dollars by calendar year (`r3_volume_by_year.csv`): −28% from 2007 to 2009 (counts
−45%), then +72% to 2011; −6% from 2019 to 2020 (counts −20%), then +66% in 2021.

## Part E. Forecast frozen on 2026-12-02

`forward_volume.csv`, `forward_balance.csv`; their hashes and the inputs are in `forward_frozen.json`. Origin 2026-08
for volume, the book at 2026-09, Fed baseline, hazard M1. The script reproduces the registered projection for E1
(dollars and the 2028-12 balance) before writing.

| | 2026-12 | 2027-12 | 2028-12 | New lending 2027 | 2028 |
|---|---|---|---|---|---|
| Hazards + C1 (recommended) | $131.3bn | $135.0bn | $139.1bn | $26.9bn | $28.1bn |
| Hazards + E1 (registered projection) | $131.1bn | $132.5bn | $133.5bn | $24.5bn | $24.7bn |
| Hazards + K2 | $130.9bn | $132.6bn | $134.7bn | $24.9bn | $25.9bn |
| Trend: book balance plus its 24-month change, pro rata | $130.0bn | $137.5bn | $145.0bn | | |
| No change | $128.2bn | $128.2bn | $128.2bn | | |

The balance at 2026-09 is $128.4bn. K2's counts are 33,010 in 2027 and 33,202 in 2028, with the average size rising
from $741k at 2026-09 to $799k at 2028-12. `forward_scores.csv` is empty until the first later SBA file.

## Departures from the specification, and checks

1. **The first run of script 78 wrote the two history-alone rows from an empty book.** At the data date every open
   loan has its last month set to 2026-09, so the rule "still open after T" selected no loan and the book balance
   was zero. The three model forecasts were not affected. The rule was replaced by the active book of the
   projection, a check on the starting balance was added, and the script was rerun the same day, before anything was
   published. `forward_volume.csv` is byte-identical between the two runs.
2. **"The chosen K" in Part B** was read as the K with the lowest 12-month error (K2), although the choice in Part A
   kept C1.
3. **Scenario and hazard in Part E.** The specification names the Fed baseline and the registered hazards; the
   script uses M1 only, the model of the registered projection's headline.
4. **Part D uses the registered projection** (E1 volume), not the Part E forecast with C1, as specified.
5. No outcome dated after T enters a forecast in Parts A and B beyond the realised macro path and the recorded term,
   as in rounds 1 and 2: counts are the registered forecasts at T, sizes use months up to T, and the trend uses
   book balances at T and T−24.

## What the three rounds support

- **Balance at T+24.** The registered hazards with a volume forecast that follows recent lending (C1) are within
  10% at 25 of 29 origins, against 19 for the registered combination and 25 for a trend in the book balance. The
  model is as good as the trend, not better; it adds the split into runoff and new lending.
- **Volume.** Counts are forecast without bias by simple methods; loan size moved in two steps; no method is
  distinguishable from exponential smoothing; macro terms give no measurable gain for dollars or for counts.
- **Loss dollars over 24 months** do not depend on the volume forecast.
- **A scenario response of new lending** is not supported by any back-test here; a stated range is given instead.
- **Exit dollars and the charge-offs of loans not yet made** remain open.

# Round 4 (2026-12-02)

Specification, written before the runs and not edited since: `docs/loan_book_followup_round4.md`. Code:
`scripts/_p4x_vol.py`, `79_p4x_origins4.py`, `80_p4x_monitor4.py`, `81_p4x_score.py`, `82_p4x_stress4.py`,
`78_p4x_forward.py walk` and `src/mval/p4score.py`. Outputs: `reports/p4x/r4_*` and `forward_walk.csv`. Nothing in
`reports/p4` and neither frozen file was changed (their hashes are checked by scripts 78 and 81). Every origin but
2024-06 had been seen before this round.

## Part A. The balance table completed

Balance at T+24, 29 origins: origins inside 0.90–1.10, mean absolute log error, mean of forecast ÷ recorded
(`r4_book_summary.csv`). The run reproduces the US ratios of round 3 to 1.2e-15 and, for S1, those of rounds 1 and 2.

| Method | Registered Decembers (8) | Even-year Decembers (7) | Junes (14) | All 29 | Error | Mean ratio |
|---|---|---|---|---|---|---|
| Hazards + V2a, registered | 4 | 5 | 10 | 19 | 0.099 | 0.906 |
| Hazards + E1 | 5 | 6 | 11 | 22 | 0.072 | 0.956 |
| Hazards + S1 (drift model alone) | 7 | 7 | 13 | 27 | 0.069 | 0.948 |
| Hazards + C1 (recommended) | 7 | 6 | 12 | 25 | 0.068 | 0.952 |
| Hazards + recorded volume | 7 | 7 | 14 | 28 | 0.034 | 0.985 |
| Trend in the book balance | 7 | 6 | 12 | 25 | 0.063 | 0.964 |
| No change | 2 | 2 | 3 | 7 | 0.159 | 0.854 |

S1 is outside the band only at 2009-12 and 2010-06. It is closer than C1 at 12 of 29 origins and closer than the
trend at 12 (Diebold–Mariano p = 0.93 and 0.48), so the three are not distinguishable. C1 stays the recommended
volume method, as written before the run: it was chosen in round 1 on the 12-month volume error, before any balance
had been computed.

The forecasts are low on average. With C1 the forecast is below the recorded balance at 23 of 29 origins; the mean
ratio is 0.928 at the 13 origins to 2015-12 and 0.972 at the 16 from 2016-06.

By processing group, origins inside 0.90–1.10 of 29, then mean absolute log error (`r4_group_summary.csv`; share of
the recorded balance at T+24, averaged over origins: Express 3%, Preferred 75%, Standard/other 21%):

| Method | Express | Preferred | Standard/other |
|---|---|---|---|
| Hazards + V2a, registered | 24, 0.050 | 10, 0.117 | 23, 0.074 |
| Hazards + E1 | 22, 0.095 | 22, 0.084 | 22, 0.062 |
| Hazards + S1 | 21, 0.074 | 25, 0.078 | 23, 0.076 |
| Hazards + C1 | 21, 0.071 | 25, 0.077 | 24, 0.063 |
| Hazards + recorded volume | 19, 0.088 | 28, 0.036 | 28, 0.035 |
| Trend in the group's balance | 17, 0.087 | 22, 0.071 | 21, 0.081 |
| No change | 27, 0.047 | 1, 0.192 | 18, 0.128 |

The registered model's miss is in Preferred, three quarters of the balance (10 of 29). The hazards with C1 are
inside the band at more origins than the group's own trend in each group; in Preferred the trend has the lower
error. For Express, no change is the best forecast (27 of 29), and the hazards miss it at 10 origins even with
recorded volume.

## Part B. An interval from the back-test

Recorded ÷ forecast over the 29 origins (`r4_interval.csv`):

| Months ahead | C1: 10% | 50% | 90% | range | Trend: 10% | 50% | 90% | range |
|---|---|---|---|---|---|---|---|---|
| 6 | 0.990 | 1.009 | 1.027 | 0.965–1.082 | 1.000 | 1.030 | 1.052 | 0.985–1.097 |
| 12 | 0.975 | 1.019 | 1.105 | 0.956–1.142 | 0.979 | 1.034 | 1.093 | 0.969–1.129 |
| 18 | 0.965 | 1.032 | 1.130 | 0.946–1.261 | 0.965 | 1.036 | 1.137 | 0.944–1.169 |
| 24 | 0.963 | 1.047 | 1.157 | 0.925–1.329 | 0.949 | 1.044 | 1.125 | 0.922–1.215 |

S1 was added to the file (24 months: 0.979, 1.056, 1.101).

**The check on later origins is weak for C1.** For each of the 16 origins from 2016-06, the 10%–90% interval was
computed only from origins whose 24-month window had closed (`r4_interval_check.csv`). The recorded balance fell
inside it at 8 of 16 for C1 (2 above, 6 below) and at 11 of 16 for the trend (0 above, 5 below). An 80% interval
that held would contain about 13. The six below are 2016-06 to 2018-12: the windows closed by then were the ones in
which lending grew fastest and the forecasts were lowest, so the interval started at 1.04 and the recorded balance
came in at 0.92 to 1.03 of the forecast. The interval therefore describes the 29 past errors and moves as origins
are added.

Attached to the frozen C1 forecast (`r4_forward_interval.csv`; the 24-month points are used for 2028-09 and 2028-12):

| | Forecast | 10% | 50% | 90% | range |
|---|---|---|---|---|---|
| 2027-09 | $133.9bn | $130.6bn | $136.5bn | $148.0bn | $128.0bn–$153.0bn |
| 2028-09 | $137.9bn | $132.8bn | $144.4bn | $159.6bn | $127.5bn–$183.3bn |
| 2028-12 | $139.1bn | $133.9bn | $145.7bn | $161.0bn | $128.6bn–$184.9bn |
| Trend, 2028-12 | $145.0bn | $137.6bn | $151.4bn | $163.1bn | $133.7bn–$176.1bn |

## Part C. The scoring rule replayed at the 29 origins

One release per quarter; a method is flagged at the first release where it is outside its band for the second
time in a row (`r4_monitor.csv`).

| Quantity, method | Outside at 24 months | Of those, flagged before the 24-month release | by 12 months | Flagged but inside at 24 months | Median first flag (months) |
|---|---|---|---|---|---|
| Balance, hazards + C1 | 4 | 4 | 1 | 0 | 15 |
| Balance, trend | 4 | 4 | 1 | 0 | 16.5 |
| Balance, hazards + S1 | 2 | 2 | 0 | 2 | 16.5 |
| Balance, hazards + E1 | 7 | 4 | 1 | 0 | 18 |
| Balance, hazards + V2a | 10 | 3 | 0 | 1 | 21 |
| New-loan dollars, C1 | 2 | 2 | 2 | 0 | 9 |
| New-loan dollars, E1 | 2 | 2 | 2 | 0 | 6 |
| New-loan dollars, S1 | 0 | 0 | 0 | 3 | 6 |
| New-loan dollars, K2 | 3 | 2 | 2 | 0 | 6 |
| New-loan dollars, V2a | 7 | 4 | 0 | 0 | 18 |
| New-loan count, E1 | 3 | 2 | 2 | 0 | 12 |
| New-loan average size, K2 | 3 | 2 | 0 | 1 | 19.5 |

For the recommended combination the rule flagged each of the four balance misses before the 24-month release and
raised no false alarm, but only one of the four within a year. It is slow for a forecast that drifts: of the ten
balance misses of the registered combination it flagged three before the 24-month release, because the ratio left
the band late and by a small margin. The balance band is wide relative to how slowly the balance moves; the volume
bands flag earlier (both misses of C1 within 12 months). The frozen rule is not changed.

## Part D. Origin 2024-06

Not scored in any earlier round; window to 2026-06, recorded balance $128.3bn (`r4_new_origin.csv`). Forecast ÷
recorded:

| Method | 6 months | 12 months | 18 months | 24 months |
|---|---|---|---|---|
| Hazards + V2a, registered | 0.965 | 0.927 | 0.912 | 0.892 |
| Hazards + E1 | 0.974 | 0.945 | 0.936 | 0.924 |
| Hazards + S1 | 0.980 | 0.961 | 0.967 | 0.968 |
| Hazards + C1 | 0.976 | 0.952 | 0.950 | 0.944 |
| Hazards + recorded volume | 0.990 | 0.982 | 0.977 | 0.974 |
| Trend | 0.958 | 0.936 | 0.927 | 0.918 |
| No change | 0.945 | 0.910 | 0.889 | 0.868 |

New-loan dollars over 24 months: V2a 0.79, E1 0.87, S1 0.98, C1 0.92, K2 0.94; counts (E1) 0.99; average size (K2)
0.95. The registered combination and no change are outside the balance band at 24 months; the rule flags the
registered combination at the 24-month release and nothing else. With C1 the balance is inside the band and 5.6%
low; recorded ÷ forecast (1.059) is inside the 10%–90% interval of Part B. By group at 24 months, C1: Express 0.94,
Preferred 0.93, Standard/other 1.04; trend: 1.06, 0.91, 0.98. The window overlaps those of 2022-12 to 2023-12.

## Part E. Scoring

`src/mval/p4score.py` holds the bands, the two-in-a-row rule and the recorded side (new lending and the balance from
a loan table). `scripts/81_p4x_score.py` first checks the hashes of the frozen files and that these functions
reproduce the recorded side of the 2024-06 back-test at 3, 12 and 24 months, then scores each quarter-end that
has passed the completeness check and appends to `forward_scores.csv`. Run on 2026-12-02 it wrote nothing: the
last complete month is 2026-08. The overwrite option of script 78 was removed.

## Part F. New lending going into a downturn

**1. Earlier origins** (`r4_early_origins.csv`). US forecast ÷ recorded; dollars with C1, counts with E1:

| Origin | Dollars, 12 months | Dollars, 24 months | Counts, 12 months | Counts, 24 months |
|---|---|---|---|---|
| 2006-12 | 1.03 | 1.15 | 1.00 | 1.23 |
| 2007-06 | 1.15 | 1.42 | 1.20 | 1.59 |
| 2007-12 | 1.15 | 1.27 | 1.37 | 1.54 |
| 2008-06 | 1.46 | 1.26 | 1.42 | 1.27 |
| 2008-12 | 1.07 | 0.92 | 0.75 | 0.63 |
| 2009-03 | 0.72 | 0.62 | 0.57 | 0.49 |
| 2009-09 | 0.98 | 0.81 | 1.18 | 1.20 |
| 2019-06 | 1.17 | 1.00 | 1.19 | 1.13 |
| 2019-12 | 1.12 | 0.86 | 1.24 | 1.04 |
| 2020-06 | 0.68 | 0.65 | 0.69 | 0.66 |

The file has all twelve quarter-ends 2006-12 to 2009-09, the nine from 2018-06 to 2020-06, and E1 and S1 for
dollars. Going into 2008–09 the highest ratio for dollars is 1.46 at 12 months (2008-06) and 1.42 at 24 months
(2007-06): recorded lending was about 70% of the C1 forecast. For counts it is 1.57 (2008-03) and 1.69 (2007-09),
recorded about 60% of forecast. From the trough the error turns: at 2009-03 recorded dollars were 1.6 times the
forecast over 24 months, and at 2020-06 1.5 times. In 2020 the fall was short: the forecasts made in 2019 were
high by 2% to 17% at 12 months and, once lending had recovered, low by up to 14% at 24.

**2. State panel** (`r4_panel.csv`). 34 states with 80.0% of loans, 2002Q1 to 2025Q1, 3,162 state-quarters, none
without a loan. Four-quarter change in log counts on the four-quarter change in the state unemployment rate
(percentage points):

| | Same quarter | 95% interval | Four quarters earlier |
|---|---|---|---|
| State effects, clustered by state | −0.049 | −0.058 to −0.040 | +0.026 |
| State effects, clustered by state and quarter | −0.049 | −0.073 to −0.025 | +0.026 |
| State and quarter effects, clustered by state | −0.052 | −0.073 to −0.031 | −0.019 |

A state whose unemployment rate rose one point more had about 5% fewer loans in that year. The sign is the same
with and without quarter effects and both intervals exclude zero.

**3. Out of sample** (`r4_panel_oos.csv`). 18 December origins 2006–2023; the coefficient estimated on quarters to
T, applied to the realised change in each state's rate. Mean absolute log error of the 12-month count, total of
the 34 states: 0.1124 unadjusted, 0.1113 adjusted (Diebold–Mariano p = 0.97). At the three downturn origins: 0.209
unadjusted, 0.251 adjusted. By origin, forecast ÷ recorded: 2007-12 1.386 → 1.382 (the coefficient to 2007 was
−0.001); 2008-12 0.927 → 0.668 (coefficient −0.117, estimated on the fall of 2008, applied to a year in which
unemployment kept rising and lending recovered); 2019-12 1.252 → 0.975.

**Rule outcome** (`r4_stress.json`). Sign and intervals pass; the adjusted forecast is not better at the downturn
origins. By the rule, no response of new lending to unemployment is established for forecasting, even with the
realised unemployment path, and the range for stress is the one recorded in step 1.

## Part G. The frozen forecast as a walk

`78_p4x_forward.py walk` recomputes the forecasts, reproduces both frozen files to within 1e-9 and writes
`forward_walk.csv` without touching them. Hazards with C1, 2026-09 to 2028-12:

| | $bn |
|---|---|
| Balance at 2026-09 (book $128.2bn plus $0.2bn of loans disbursed in 2026-09 so far) | 128.4 |
| New lending, 2026-09 (part not yet recorded) to 2028-12 | +63.5 |
| Payoffs | −29.3 |
| Charge-offs, at balance | −3.2 |
| Scheduled repayment | −20.3 |
| Balance at 2028-12 | 139.1 |

With E1 new lending is $57.5bn and the balance $133.5bn. Scheduled repayment is the remainder; it includes the
amortisation of the loans made in the window.

## Part H. Loss dollars over two years

Charge-off dollars of the book over 24 months, 29 origins (`r4_loss_dollars.csv`, from `r2_runoff_*.csv`). Carried
forward needs a previous window, so it is scored at 25 origins.

| | Origins | Mean abs log error | Mean forecast ÷ recorded | Inside 0.75–1.25 | Recorded ÷ forecast: 10%, 50%, 90% |
|---|---|---|---|---|---|
| M1 | 29 | 0.722 | 2.23 | 6 | 0.17, 0.56, 1.55 |
| M1v | 29 | 0.413 | 1.02 | 14 | 0.58, 1.00, 2.38 |
| M1 | 25 | 0.808 | 2.40 | 3 | 0.16, 0.51, 1.67 |
| M1v | 25 | 0.458 | 1.03 | 10 | 0.55, 0.96, 2.61 |
| Carried forward | 25 | 0.460 | 1.20 | 6 | 0.45, 0.97, 1.95 |

M1v has the lowest error, level with carrying the last two years forward, and no bias on average. By the rule
written before the run, the nine-quarter figure to use is M1v's $1.92bn, not M1's $3.03bn. The range is wide:
recorded dollars were between 0.58 and 2.38 times the M1v forecast at the 10% and 90% points, and M1v was low by a
factor of 2.8 to 3.4 at the origins 2013-12 to 2014-12, where recorded charge-off dollars of the book were highest.

## Departures from the specification, and checks

1. **Panel window and source.** The state unemployment files on disk end at 2025-04, so the panel runs 2002Q1 to
   2025Q1 and not to 2026Q2. The 34 series came with the driver download of the valuation study, not from the
   credit-loss study as the specification says. Their quarterly means are published as `r4_state_unemployment.csv`.
2. **Hazards at 2024-06** were fitted with the functions of script 70 (the three logits and the severity model),
   not through script 73: the commercial real estate price series that script 73's other candidates need ends
   before the window does. The registered hazards do not use it.
3. **The out-of-sample rule was applied to the total of the 34 states.** State-level errors are in the file beside
   it (0.158 against 0.157 over all origins, 0.244 against 0.277 at the downturn origins); the outcome is the same.
4. **Additions.** S1 in the interval table; S1 and K2 dollars in the replay.
5. The two-way clustered fit warns about the standard errors of some state dummies; the two reported coefficients
   are not affected.
6. **The walk uses hazard M1**, the hazard of the frozen forecast. In the registered projection M1v gives $1.1bn fewer
   charge-off dollars and a 2028-12 balance $0.9bn higher ($134.4bn against $133.5bn), under 1%.
7. No outcome after T enters a forecast beyond the realised macro path and the recorded term. The scoring
   functions were checked against the back-test's recorded side at 2024-06 before use.

## What the four rounds support

- **A two-year balance forecast.** The hazards for runoff plus C1 for new lending: within 10% at 25 of 29 past
  origins and at the one origin scored afterwards (0.944), low by 5% on average, with recorded ÷ forecast between
  0.96 and 1.16 at the 10% and 90% points. It does as well as the balance's own trend on the count (25 each) and
  is inside the band more often than the group's trend for Express and Standard/other loans. With the trend put on
  the balance definition of its target (added 2026-12-03, `r4_trend_same_definition.csv`) the trend is the closer of
  the two at 20 of 29 origins and level with it for Preferred loans (25 each); the difference is not significant
  (p = 0.17). The drift model alone did better on the count (27) and is not distinguishable.
- **Monitoring.** The frozen two-in-a-row rule would have flagged every balance miss of the recommended
  combination before the 24-month release, most of them late; the volume bands flag earlier.
- **Stress.** Going into 2008–09 recorded lending was about 70% of a forecast that follows recent lending over one
  and two years, and counts about 60%; after the trough it was 1.5 to 1.6 times the forecast. In sample a point of
  state unemployment goes with 5% fewer loans; used for forecasting it does not help. A stress case for new lending
  is therefore a range taken from these origins.
- **Loss dollars.** M1v for the dollar figure, with a wide range; M1 over-forecasts by a factor of two on average.
