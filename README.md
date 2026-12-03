# Ranked right, booked wrong: validating a loan-loss forecast, input by input

[![tests](https://github.com/lyz44git/prepayment-and-avm-model-validation/actions/workflows/tests.yml/badge.svg)](https://github.com/lyz44git/prepayment-and-avm-model-validation/actions/workflows/tests.yml)

<sub>Latest version · results as of 2026-12-03 · [details](#latest-version)</sub>

**The small-business loss model still told riskier loans from safer ones in the later years, yet it predicted 2.8
write-offs for every one SBA recorded. The same thing happened, in different forms, in the other two inputs to a
lifetime loss estimate: how long loans stay on the books and what the collateral is worth. In each case a model that
ranks well missed a level that a bank would have to book or monitor, and only a check against outcomes showed how large the miss was.**

A bank sets money aside for the loans it expects to lose, and for that it needs three estimates: when borrowers stop
paying and how much is lost, how long each loan stays on the books, and what any collateral is worth. This repository
builds a model for each and tests it on later years the models never saw. The small-business model picked out the
riskier loans but over-predicted write-offs; a mortgage model came close on home sales and missed many new mortgages;
a home-value model grew less accurate while the usual monitoring statistics stayed quiet.

A loss in dollars is also a loss rate times a balance, so a fourth study forecasts how large the small-business
book will be in two years. Its first specification missed, because a macro model set new lending too low. The forecast the study ends on was chosen after those results were seen. It takes runoff from the loss models and new lending from recent lending: it was within 10% of the recorded balance at 25 of 29 past dates, as was the balance's own two-year trend, runs 5% low on average, and puts the book at $139bn at the end of
2028, from $128bn. That figure is frozen and will be scored as SBA publishes later quarters.

The four studies miss for a shared reason, and it lies in the shape of the data: many loans and few periods.
Fifty-two million loan-months settle which loans are riskier than others in the same month. The level in a given
year, of write-offs, of new lending or of prepayment, rests on far less: one downturn in the years the loss model
was fitted on, three years of property records under one range of mortgage rates, and eight two-year test windows
that do not overlap. The levels moved with events no model here had a variable for, among them a payment-relief
programme, a higher loan limit and a vendor's ageing values. What helped in each study was a step that uses the
latest outcomes: recalibrating to them, extrapolating them, or monitoring against them. Both results have a long
record in the forecasting literature ([the argument](#the-argument-many-loans-few-periods),
[discussion](#8-discussion-what-earlier-work-predicts-and-what-these-data-add)). The reports measure them in loan
data, one input at a time, and end with what each model can still be used for.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure0-dark.svg">
  <img src="figures/figure0.svg" alt="Overview: for each of four inputs to a loss forecast, what held up (ranking AUC 0.68 for write-offs, a balance forecast that follows recent lending within 10% at 25 of 29 dates, sales 1.04 times actual, blend error 11.4%) and what was missed (write-offs 2.8 times actual, the macro volume model within 10% at 19 of 29 dates, new liens 0.70 times actual, error rose while PSI stayed quiet), each feeding a loss forecast that is a loss rate times a balance; checks against outcomes showed how large the misses were." width="100%">
</picture>

## Summary

| Question | Study and data | What the later period showed | What it can be used for |
|---|---|---|---|
| How many small-business loans will be written off, and for how much? | Credit loss on public SBA 7(a) data: 919,479 loans, 52M loan-months, 2006–2026 | A loan-term field revised after default leaked the outcome (challenger AUC 0.935, 0.737 without it). The logit champion predicted 2.8 times the recorded charge-off count in 2020-01 to 2026-09, and 1.75 times outside April 2020 to December 2021, when SBA made borrowers' payments. Three rounds of fixes, each with its rule fixed in advance, cut the typical 24-month backtest error by a third to a half; the best reached five of eight origins where the rule asked for six. | A lifetime loss stated as a range: three revised models put gross lifetime write-offs of the active book at 3.5–4.5% of estimated balance under the Fed baseline. The range reflects model assumptions and is not a confidence interval. Not for 24-month forecasts. |
| How large will the book be in two years? | Loan-book size on the same SBA 7(a) data: runoff of the book and monthly new-loan volume in 40 series, 2001–2026; 29 half-yearly forecast origins, eight of them fixed in advance | The first specification, with a macro model for new lending, was within 10% of the recorded balance at 4 of the 8 origins fixed in advance: it set loan sizes too low. Runoff from the loss models plus a forecast that follows recent lending is within 10% at 25 of 29 origins, as is the balance's own two-year trend, and at 0.94 of recorded at an origin scored afterwards. It runs 5% low on average and misses after the 2008–09 and 2020 downturns. | A two-year balance forecast with a range: $139.1bn at 2028-12, $134bn to $161bn from its past errors, frozen for scoring at later SBA releases. Under stress, new lending as a stated range. Not for the dollars leaving the book, charge-offs on loans not yet made, or a modelled response of lending to a scenario. |
| How long will mortgages stay on the books? | Prepayment hazard on licensed property records: 22.9M property-months, 2022–2025 | The logit forecast about 1.04 sales per recorded sale; both models under-predicted new first liens by 26–30%. LightGBM's ranking edge vanished out of time, so the logit stayed champion. Three of four rate shocks ended outside the training rates. | Sales usable. Trailing recalibration fixes the combined pool rate, not the split between exits (out of time 1.16 predicted sales and 0.78 new liens per recorded one), so new liens are not supported; no house-price stress use. |
| Can a vendor home value serve as a benchmark? | Home-valuation models on licensed records: 2.4M arm's-length sales, 2022–2025 | One vendor AVM sat 32% below sale prices; another tracked the recorded sale price too closely to be a pre-sale value. A challenger blend had a median error of 11.4% against 16.3% for the best usable vendor on later sales; in nine unseen states, over all months, 12.2% against 12.0%. Its error rose while PSI stayed flat. | Vendor fields are not benchmarks. The blend is a monitoring benchmark in the states it was trained on. |

Only the SBA study computes a lifetime dollar loss, from the SBA loans' own payoff history and charge-off amounts.
The two housing studies use separate property records to show how a lender would validate the other two inputs for
mortgage collateral. The book-size study uses the same SBA loans and the same hazards as the credit-loss study.
Sections 1 to 4 are the SBA studies and sections 5 to 7 the mortgage studies. Section 8 reads the results against
earlier work, section 9 follows the models from question to monitoring, and section 10 gives the limits on use.

<details><summary><b>Technical summary</b></summary>

The SBA study fits cause-specific monthly logit hazards for charge-off and payoff on all events and 5% of other months
(intercept-corrected), a fractional-logit severity on the original amount, and a LightGBM challenger; fit 2006–2017,
validation 2018–2019, out of time 2020-01 to 2026-09, nine hold-out states. Out of time, charge-off AUC is 0.737 for
LightGBM and 0.681 for the logit, and both over-predict by more than two times. Remediation was pre-specified round by
round; the best candidates reached five of eight 24-month origins within ±25% (recalibrated model) and four of six
lifetime-to-date origins (downturn-exposure model), short of six and five. Lifetime loss of the 2026-09 active book
under the Fed 2026 scenarios is 3.5–4.5% of estimated balance across the three revised models, and the severely adverse scenario
moves each by −0.05 to +0.53 points, less than the choice of model. The loan-book study projects the same hazards with
estimated balances at eight origins, forecasts monthly new-loan volume in a 40-series hierarchy (seasonal naive,
exponential smoothing, a regression with seasonal ARIMA errors on macro terms, MinT reconciliation), and tests exit
dollars, volume and the balance 24 months ahead against four rules hashed in advance; one was met after a documented deviation, none under the rules as written. Four later rounds, each specified before it was run, put the balance at 29 origins beside its own two-year trend, split new-loan dollars into counts and loan size, froze a forecast to 2028-12 for scoring at later SBA releases, and gave the recommended combination its accuracy by processing group, a range from its back-test errors, a result at one further origin and a range for new lending around two downturns. The mortgage study tests recorded sales and new first
liens as prepayment proxies, out of time, out of state and under rate shocks; the valuation study compares vendor
values and challengers on later sales, hold-out states and their intersection. Each study ends with the uses its model
supports, the inputs that were known only after the fact, and a log of findings with their status.
</details>

<details><summary><b>Glossary</b></summary>

| Term | Meaning |
|---|---|
| Monthly hazard | The chance of an event this month for a loan still open at the start of the month. |
| Competing risks | A loan that pays off today cannot be written off tomorrow, so the two exits are modelled together. |
| Charge-off (write-off) | The lender records a loan amount as a loss, often months or years after the borrower stopped paying. |
| Severity | In the SBA study, the share of the original loan amount written off when a charge-off happens. |
| Gross write-offs | Losses recorded before any later recoveries are subtracted; the dollar outcome of the SBA study. |
| Vintage or cohort | Loans approved in the same period, tracked as a group as they age. |
| Champion and challenger | The current model and a candidate tested against it. |
| AUC (ranking) | How often a loan that had the event got a higher score than one that did not; 0.5 is a coin flip. |
| Calibration (level) | Whether predicted counts or dollars match what happened, overall and within groups. |
| Predicted ÷ actual | The level check used throughout: 1 is right, 2 means twice what happened. |
| Out-of-time test | Fit on earlier records, then check predictions against a later period. |
| Backtest | Start at an earlier date, forecast for the loans open then, and compare with what was later recorded. |
| Runoff | Loans leaving the book through payoff or charge-off, and the balance repaid on schedule. |
| Exit dollars | The estimated balance of the loans that pay off or are charged off in a period. |
| Run rate | A benchmark with no model: the share of the balance that left over the previous two years, applied again. |
| Forecast ÷ recorded | The same level check as predicted ÷ actual, as the loan-book study writes it. |
| Lifetime expected credit loss (CECL) | The loss expected over the remaining life of the loans, allowing for repayments; the basis of a bank's allowance under US accounting. |
| Overlay | A documented judgement that changes a model's input or output, such as an adjustment for a payment-relief programme. |
| Prepayment proxy | A home sale or a new first mortgage, taken as evidence that the earlier loan ended. |
| CPR | The annualised share of a pool that prepays if this month's pace continued. |
| AVM | An automated valuation model: an estimate of a home's value from its attributes and nearby sales. |
| Median absolute percentage error | Sort the valuation errors as shares of the sale price and take the middle one. |
| PSI | Population stability index: how much the distribution of a score or input has moved from a reference period. |
| Percentage point (pp) | The difference between two percentages; 100 basis points make one percentage point. |
</details>

## The argument: many loans, few periods

A loan-level model answers two questions from very different amounts of evidence.

*Which loans are riskier than others?* The answer comes from comparing loans in the same month, and there are
hundreds of thousands of them. *How many will be written off, or how much will be lent, in a given year?* That
answer comes from comparing months and years, which are few and move together. A macro variable takes one value a
month for every loan, so the evidence on its coefficient is limited by the number of periods and not by the number
of rows once there are enough loans in each month, the point [Moulton (1990)](https://doi.org/10.2307/2109724) made about aggregate variables in micro data. The credit-loss study shows it on 52
million rows: the unemployment coefficient falls from 0.215 to 0.103 when approval-era effects enter, and once
neighbouring months are allowed to be correlated it is at the edge of significance.

Earlier work leads one to expect three things from data of this shape.

1. **The ranking travels; the level may not.** [Rajan, Seru, and Vig (2015)](https://doi.org/10.1016/j.jfineco.2014.09.012) show a default model fitted in one lending regime
   under-predicting defaults in the next. [Hand (2006)](https://doi.org/10.1214/088342306000000060) argues that the edge of flexible classifiers over simple ones
   shrinks once the population drifts between fit and use.
2. **Levels fail through shifts, and a forecast that follows the latest level is hard to beat.** [Clements and Hendry (1996)](https://doi.org/10.1002/(SICI)1099-1255(199609)11:5%3C475::AID-JAE409%3E3.0.CO;2-9) and
   [Castle, Clements, and Hendry (2015)](https://doi.org/10.1016/j.ijforecast.2014.11.002) treat unforeseen shifts in the level of a series as a leading source of forecast failure, and show that
   devices which adapt to the latest level (intercept corrections, differencing, exponential smoothing) stay close
   after a shift, at the price of a noisier forecast; none sees the shift coming. Simple benchmarks have matched
   models with economic content for exchange rates, even with the models given the realised values of their inputs
   ([Meese and Rogoff 1983](https://doi.org/10.1016/0022-1996(83)90017-X)), for inflation ([Atkeson and Ohanian 2001](https://doi.org/10.21034/qr.2511)) and for stock returns ([Welch and Goyal 2008](https://doi.org/10.1093/rfs/hhm014)); in the M4 competition of 100,000 series
   most of the leading entries combined simple statistical methods ([Makridakis, Spiliotis, and Assimakopoulos 2020](https://doi.org/10.1016/j.ijforecast.2019.04.014)). For banks, [Guerrieri and Welch (2012)](https://www.federalreserve.gov/pubs/feds/2012/201249/201249abs.html) find that the macro
   variables of the stress tests help forecast some measures and not others, with uncertainty wide enough to blur
   the difference between scenarios.
3. **A response measured across units is not the response of the total.** A coefficient estimated across states,
   with what all states share removed, measures how they differ from one another; [Nakamura and Steinsson (2018)](https://doi.org/10.1257/jep.32.3.59) and [Chodorow-Reich (2020)](https://doi.org/10.1016/j.jedc.2020.103875) set out why it
   cannot be carried to the aggregate without further assumptions.

The four studies bear out all three.

| | Credit loss | Book size | Prepayment | Home valuation |
|---|---|---|---|---|
| Held up: differences across loans, homes or states | Out-of-time AUC 0.68 for the logit, 0.74 for LightGBM | Across 34 states, a point more rise in unemployment over a year goes with about 5% fewer loans in a quarter than a year earlier | Out-of-time sale AUC 0.64 for the logit | Blend error 11.4% on later sales against 16.3% for the best usable vendor |
| Missed: the level through time | 2.8 predicted write-offs per recorded one out of time | Macro volume model up to 31% low; balance within 10% at 4 of 8 origins | New first liens 30% under-predicted | Challenger error up from 11.1% to 12.9% in 14 months |
| What the level moved with | SBA made borrowers' payments from April 2020 to December 2021; the model over-predicts every cohort approved in FY2009–18 | Loan size stepped up in 2010–11 and 2020–21, the years of the higher loan limit and the fee waivers | Not settled: the shortfall was 20% before the 2024 rate dip, and the refinancing incentive is measured by a proxy | Vendor values of a 2022 vintage; for the challenger, not identified |
| A simple method that did as well | Carrying two years of charge-off dollars forward: error 0.46, as for the best hazard | Exponential smoothing: error 0.115 against 0.158 for the macro model. The balance's own trend: 25 of 29, as for the method | A flat rate: pool error 0.42 points against 0.43 for the fixed model; updated monthly, last month's rate 0.34 and the recalibrated logit 0.30 | None did as well: hedonic regression 14.5% and prior sale times a price index 14.6%, against 11.4% for the blend |
| What showed the miss | An outcome trigger fired before five of six misses; a drift statistic before two | A two-in-a-row rule flagged all four balance misses, at a median of 15 months | Predicted ÷ recorded by exit, month by month; trailing recalibration is kept as the monitoring control | An outcome trigger fired; PSI stayed at or below 0.012 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure1-dark.svg">
  <img src="figures/figure1.svg" alt="Three panels: 24-month charge-off dollar forecasts against actual at eight origins for the logit and the logit with approval-era effects; AUC of the monthly sale hazard for the logit and LightGBM in sample and out of time; median valuation error of vendor values and challengers." width="100%">
</picture>

**Figure 1. Each input missed in a different way: write-off forecasts were off by up to seven times, the sale-ranking
edge of the flexible model closed out of time, and valuation errors depended on the method.**
<details><summary>Notes</summary>

Panel A: predicted ÷ actual charge-off dollars over the 24 months after each December origin (2009–2023) for the book of SBA 7(a) loans at risk, from the first backtest (script 43; logits refitted on data to each origin, realised macro path, no relief overlay); the band is ±25% (0.75–1.25), the pass band fixed before the run, and 1 is a perfect forecast. The faint lines only guide the eye: the eight two-year windows do not overlap, but the models share fitting data and conditions persist, so the errors need not be independent. Panel B: AUC of the monthly sale hazard for the prepayment logit (champion) and monotone LightGBM (challenger) in the training months, out of time and in hold-out states out of time; 0.5 is a random ranking, and the number on the right is LightGBM minus logit. Panel C: median absolute percentage error of two vendor value fields, the hedonic baseline and the challengers on the same 419,615 out-of-time sales, the ones every estimator covers (the text quotes each on its own coverage, 11.4% against 16.3%).
</details>

## Data and their limits

Public SBA loan records for credit loss and book size; licensed property, deed, lien and household records for
prepayment and valuation. None of it is bank, servicer or bureau data. Numbers are read from aggregate tables in
`reports/`, and the headline ones are checked by tests.

The processing checks found issues that moved numbers slightly, such as the input-date checks of the credit-loss study (finding L15: the champion's out-of-time ratio 2.79 becomes 2.81), and none that changed a conclusion. In the book-size study, with recorded lending in place of the forecast, the balance arithmetic and the runoff models come within 10% of the recorded balance at 28 of 29 origins; both sides use the same repayment schedule, so this checks exits and new lending, not the schedule. The main limits are in what the sources record.

| Source | What it lacks | What that does to the results | What would settle it |
|---|---|---|---|
| SBA 7(a) loan file, one snapshot dated 2026-09-30 | Earlier snapshots: each field holds its latest value | A loan term revised after default leaked the outcome (section 1). Payoff dates before mid-2005 are bulk-stamped, so the risk window starts in 2006. Back-tests read history as recorded in 2026, not as known at each origin | The quarterly files that SBA has since replaced |
| | Balances, payments, delinquency | Balances come from a level-payment schedule on both the forecast and the recorded side, so the tests bear on exits and new lending. A loss is dated by the posting of the write-off, a median of four years after disbursement and partly in batches | Servicer records |
| | Fields with one meaning throughout | The interest rate is missing for 94.5% of loans approved in FY2000–09, and business-age categories were recoded across approval eras, so their effects partly measure the era | A data dictionary with revision dates |
| One economic history | A second downturn that can be read as one: 2006–2019 holds one, and in 2020–21 SBA made borrowers' payments | Sensitivity to the economy rests on one episode; loan quality and the economy cannot be separated | More cycles. Variation across states did not help a forecast (section 4) |
| Programme terms | A model variable: the loan limit rose in 2010, and fees were waived and the guarantee raised in 2020–21 | Loan size stepped up at those dates and the macro volume model missed it. [Bachas, Kim, and Yannelis (2021)](https://doi.org/10.1016/j.jfineco.2020.08.008) show lending responding to the guarantee at a threshold in its schedule; no test of cause was run here | A dated record of programme terms as an input, which is known only as far ahead as policy is |
| Macro series | Values as first published | Back-tests use the path as later recorded and revised (on why vintages matter, [Croushore and Stark 2001](https://doi.org/10.1016/S0304-4076(01)00072-0)). That favours the macro models, which still did not beat simple methods | Real-time vintages |
| Property, deed and lien records, 2022-05 to 2025-08 | Loan payoffs, note rates, borrower income and credit | Prepayment is proxied by a sale or a new first lien. The refinancing incentive comes from the market rate of the purchase month, wrong for the 61% of stayers with a usable rate whose lien is a refinancing before 2022 | Servicer data with note rates |
| | A second rate regime; homes above 80% LTV | Three of four rate shocks, and any house-price stress, fall outside what the data cover | A longer window |
| Vendor home values | A date of valuation before the sale | One value sat 32% below prices and another tracked the recorded price; a comparison with a challenger depends on how old the vendor value is | A value stamped before the sale |
| The record of outcomes | Independent tests: the 29 origins overlap, eight two-year windows do not, and the later rounds were designed with earlier results in view | Counts inside a band describe the past, and a count over eight windows settles little (section 8) | Time: the forecast frozen on 2026-12-02 is scored as SBA publishes later quarters |

## 1. Credit loss: the champion ranked loans but over-predicted write-offs 2.8-fold.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure2-dark.svg">
  <img src="figures/figure2.svg" alt="Three panels: share of loans whose recorded term is not a multiple of 12 by final status; AUC of the charge-off hazard with and without the revised term; predicted over actual charge-offs by approval year." width="100%">
</picture>

**Figure 2. A field revised after default inflated the challenger's ranking, and the champion's errors line up with
approval year.**
<details><summary>Notes</summary>

Panel A: by final loan status, the share of SBA 7(a) term loans whose recorded term is not a whole number of years; loans cancelled before disbursement keep their approved terms. Panel B: AUC of the monthly charge-off hazard for the logit and LightGBM, in sample (2006–2019) and out of time (2020-01 to 2026-09), in the first fit (term-based features and censoring) and after the risk set was rebuilt without them. Panel C: predicted ÷ actual charge-off counts of the champion logit by approval fiscal year, in sample.
</details>

**A field that leaked the outcome.** 90% of charged-off loans carry a term that is not a whole number of years, against 10% of loans
cancelled before disbursement, which keep their approved terms: the term appears to be revised after trouble (the data dictionary gives no revision date). In the first fit,
with term-based features and censoring, LightGBM reached an out-of-time AUC of 0.935; after the risk set was rebuilt
without them, 0.737. On the same rows, adding the term features back alone restores the 0.935, so the leak is the
field itself. Charge-off is an administrative write-off about four years after disbursement, partly in
batches ([report, §2](docs/credit_loss_cecl_validation.md#2-what-the-data-record)).

**Ranking held; the level did not.** LightGBM ranks loans better than the logit (out-of-time AUC 0.737 against 0.681) but failed the
calibration part of the pre-set replacement rule, so the logit stayed champion by default, for interpretability, not
accuracy: both over-predict the validation months (logit 2.13, LightGBM 1.66 times actual) and the later years (2.79
and 2.43). Out of time the logit predicts 2.8 times the recorded charge-off count over 2020-01 to 2026-09: 1.75 times
outside April 2020 to December 2021, when SBA made borrowers' payments, and 6.7 times inside it. Ranked within each
month, so that differences in level between months do not count, the AUCs are 0.710 and 0.741.

**Cohorts, not only the economy.** The champion under-predicts loans approved FY2006–08 (0.77, 0.69, 0.82) and over-predicts every cohort from FY2009
to FY2018 (1.28–2.34). Adding approval-era effects halves its unemployment coefficient, from 0.215 to 0.103 log-odds per
point, so the forecast depends on how the model represents the loans on the books during the recession. With one
downturn and approval era, loan age and calendar time overlapping, the data cannot say how much of that change is
underwriting quality, and the era cut-points were set after seeing this table
([report, §5](docs/credit_loss_cecl_validation.md#5-did-the-loans-change-vintage-not-only-the-economy)).

<details><summary><b>Model form and literature</b></summary>

**Model form.** The champion is a cause-specific discrete-time hazard estimated as a logit, as in [Shumway (2001)](https://doi.org/10.1086/209665)
and [Campbell, Hilscher, and Szilagyi (2008)](https://doi.org/10.1111/j.1540-6261.2008.01416.x), on a case-control sample with the intercept correction of [King and Zeng
(2001)](https://doi.org/10.1093/oxfordjournals.pan.a004868). Machine learning improves default prediction in [Fuster et al. (2022)](https://doi.org/10.1111/jofi.13090); here
LightGBM ranks better and over-predicts less (2.43 against 2.79 times actual), but it still fails the calibration rule, so it does not fix the level.
</details>

<sub><b>Methods.</b> SBA 7(a) term loans as of 2026-09-30: 919,479 loans and 52,141,481 loan-months at risk in 2006-01 to 2026-09. Cause-specific discrete-time hazards for charge-off and payoff on all events and 5% of other months, intercept corrected; fit 2006–2017, validation 2018–2019, out of time 2020-01 to 2026-09; nine hold-out states. Plan hashed before fitting; six documented deviations (<a href="docs/credit_loss_deviations.md">deviations</a>).</sub>

## 2. Three rounds of fixes cut the 24-month error by a third to a half; the best reached five of eight origins against six.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure3-dark.svg">
  <img src="figures/figure3.svg" alt="Three panels: 24-month charge-off forecasts against actual at eight origins before and after remediation; monthly charge-offs in 2020-21 against forecasts made at December 2019; lifetime-to-date forecasts against actual at six origins for five models." width="100%">
</picture>

**Figure 3. Different fixes came closest on the two backtests; each stopped one origin short of its rule.**
<details><summary>Notes</summary>

Panel A: predicted ÷ actual 24-month charge-off dollars at eight December origins for the champion before remediation (first backtest) and for the logit with approval-era effects and the relief overlay, with and without trailing recalibration, each refitted on data to the origin and run with the realised macro path; the band is ±25% (0.75–1.25). Panel B: monthly charge-off dollars in 2020–2021 against forecasts made at December 2019; the shaded months are those in which SBA made borrowers' loan payments, and the relief overlay is a retrospective policy adjustment that a forecaster in 2019 could not have made. Panel C: predicted ÷ actual charge-off dollars of each origin's book from the origin to 2026-09 (losses to date, not over each loan's full life), for the lookup, the champion and the three candidates; the pre-set rule was five of six origins within ±25%.
</details>

The realised macro path barely moves 24-month forecasts (less than 3% at six of eight origins, five with a lag fix in
the payoff hazard, partly because the 12-month lag fixes the first year's inputs), and in 2020–21 it made them worse: from
December 2019 the champion predicted 7.7 times the charge-offs of April 2020 to December 2021 (7.2 times its
24-month dollars, Figure 1), when unemployment jumped
while SBA made borrowers' payments.

Three rounds of fixes followed, each with its rule written before it ran: approval-era effects, trailing
recalibration, a downturn-exposure term and a documented relief overlay. Outside the relief months, out-of-time
predicted ÷ actual moved from 1.75 to 0.72–0.83 across the candidates (some now under-predict), and the typical
24-month error fell by a third (by half including the 2019 origin, where the overlay uses hindsight). No candidate met
both rules: the best 24-month backtest reached five of eight origins against six required, and a lifetime-to-date
test, with a different model coming closest, reached four of six against five
([report, §11](docs/credit_loss_cecl_validation.md#11-remediation-three-rounds-each-with-its-rule-written-before-it-ran)).

<details><summary><b>Limits, robustness checks and how the fixes were designed</b></summary>

Two further limits: the era model
under-predicts the cohorts that make up today's book (FY2014–19 at 0.70–0.82 out of time), and each round was designed
after seeing the last, so the best-of-candidates figures are optimistic.
The backtests are retrospective: they apply a fixed specification to the realised, revised macro history, which is
not the same as a forecast made at each origin. Choosing the macro lag at each origin from the data available then
does not help (no model gains an origin; at 2009, with two years to fit on, the choice is unstable), so the fixed lag
does not explain the failure to meet the rule. Robustness checks
([report, §14](docs/credit_loss_cecl_validation.md#14-robustness-checks)) leave these
results in place: fixing the payoff lag in the backtest moves no pass count under the realised macro path, month-clustered
standard errors keep the unemployment and era effects significant (the drop in the unemployment coefficient is 0.112,
95% interval 0.095–0.166; allowing neighbouring months to be correlated widens it to 0.036–0.173 and puts the era
model's unemployment term at the edge of significance, z ≈ 2), rebuilding every table with the input-date checks moves
no fixed-lag pass count and no decision (with the lag chosen at each origin, five of seven counts move by one, because
the case-control sample changes), and an outcome trigger on trailing predicted ÷ actual counts fired before five of the six
misses with no false alarm, where a PSI computed without future data caught two. With only eight origins these counts describe the back-test; they are not a measured sensitivity and specificity.

**Policy, and how the fixes were designed.** The 2020–21 relief shows the forecast risk when policy changes loan payments directly: a relation estimated under one policy need not hold under another, the general point of [Lucas (1976)](https://doi.org/10.1016/S0167-2231(76)80003-6), here through payments rather than through behaviour; the size of the overlay is a modelling judgement, not an estimate. Each round's rule was fixed
before it ran, in the spirit of the transparency [Harvey (2017)](https://doi.org/10.1111/jofi.12530) calls for, but each round was designed after seeing the
last, which is the forking-paths risk he warns about.
</details>

<sub><b>Methods.</b> Eight origins, every other December from 2009 to 2023; models refitted on all data to each origin; each loan projected month by month with both hazards and the severity model. Lifetime test: the book at each origin projected to 2026-09 (81 to 201 months of outcomes).</sub>

## 3. The choice of model moves the lifetime loss more than the Fed's severe scenario does.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure4-dark.svg">
  <img src="figures/figure4.svg" alt="Three panels: lifetime loss as a share of estimated balance for seven model variants under the Fed baseline and severely adverse scenarios; unemployment paths of the two scenarios with published 2026 values; gross write-offs over original amount by year of charge-off." width="100%">
</picture>

**Figure 4. Across candidate models the baseline estimate spans a point, while the severe scenario moves each by about
half a point or less.**
<details><summary>Notes</summary>

Panel A: lifetime expected gross write-offs as a share of the estimated outstanding balance of the 232,292 eligible loans active at 2026-09-30 ($128bn) under the Federal Reserve's 2026 baseline and severely adverse scenarios, for the three candidates and the champion (with the relief overlay in their estimation history), the champion without the overlay, LightGBM, and the lookup, which has no macro terms. Open diamonds: the baseline estimate under one assumption about recent cohorts (report §9). Panel B: unemployment in the two scenarios, applied from their 2026Q1 start (dots: published values for 2026Q1–Q3), with straight-line reversion to the 2006–2025 average after 2029Q1; the 4-quarter changes the models use are taken from these levels. Panel C: gross charge-off dollars over original loan amounts among loans charged off in each year; this mixes cohorts and is descriptive.
</details>

The candidates put lifetime loss (gross write-offs, before recoveries) at 3.5% to 4.5% of balance under the Fed
baseline, against 6.2% for the champion with the same overlay and 5.8% without it. The severely adverse scenario moves
the candidates by −0.05 to +0.53 points and the champion by 2.0 (with the overlay) to 2.5 points (without), so the choice of model moves the estimate more than
the scenario does. The usable statement is a range
with its reasons ([report, §9](docs/credit_loss_cecl_validation.md#9-lifetime-expected-loss-at-2026-09-30)).

<details><summary><b>What moves the range</b></summary>

For one of the three (the one with the downturn-exposure term) the severe estimate is slightly below the baseline: after the scenarios end in
2029Q1, unemployment rises back to its long-run average in the baseline and falls back to it from 8% in the severe
path, and the downturn-exposure term has a negative coefficient. How the paths revert therefore matters as much as the
scenario itself. The lower end assumes the era model's under-prediction of recent cohorts does not persist; the upper
end applies the recent shortfall. Two assumptions about recent cohorts move single estimates by about half a point:
giving loans approved since FY2020 (80% of the active loans, 86% of the balance) the FY2014–19 cohort effect raises the era model from 3.5%
to 4.0%, and phasing out the recalibration factor after the scenario lowers the recalibrated model from 4.5% to 4.0%.
These are different changes applied to different models, so they do not show where the range is centred. With the
published 2026Q1–Q3 macro data shared by both scenarios, the baseline moves by 0.01 points or less. Of the stress
increment, severity contributes less than 0.01 points; the rest comes through the two hazards.
</details>

<sub><b>Methods.</b> Final models fitted on 2006-01 to 2026-09. Book: loans active at 2026-09 in the risk window; balance estimated from a level-payment schedule (missing rates set to the median). Horizon: each loan's remaining recorded term, at least 12 months (sensitivity: 24 more months, about +0.25 to +0.5 points). Expected loss = start-of-month survival × charge-off hazard × severity × original amount; the lender's retained share is pro rata to the unguaranteed part. Scenarios are hypothetical paths, not forecasts; they start in 2026Q1, three quarters before the data date.</sub>

## 4. Book size: $139bn at the end of 2028, from a forecast within 10% at 25 of 29 past dates.

Sections 1 to 3 test the loss rate; this study forecasts the balance it multiplies. The SBA 7(a) book was $128.4bn
at 2026-09. Runoff from the credit-loss hazards, plus new lending forecast as the mean of exponential smoothing and
a seasonal ARIMA with drift, puts it at $139.1bn at 2028-12:

| 2026-09 to 2028-12 | $bn |
|---|---|
| Balance at 2026-09 | 128.4 |
| New lending | +63.5 |
| Payoffs | −29.3 |
| Charge-offs, at balance | −3.2 |
| Scheduled repayment | −20.3 |
| Balance at 2028-12 | 139.1 |

Back-tested at 29 half-yearly origins from 2009 to 2023, this method was within 10% of the recorded balance two
years ahead at 25, the same count as extending the balance's own two-year trend, and at 0.94 of recorded at an
origin scored after it was chosen (2024-06). It runs low, by 5% on average, and its past errors put the 2028-12
balance between $134bn and $161bn (their 10% and 90% points). The forecast was frozen on 2026-12-02 and will be
scored each quarter as SBA publishes later data.

It is not the forecast the study started with. The first specification used a macro regression for new lending and
was scored against four rules hashed before any result was computed (the registered rules and origins); it was
within 10% at 4 of 8 origins. Everything after it was specified once those results had been seen.

**What the data look like.** New loans are 38–45% of the balance two years on, so the forecast of new lending
decides the balance. Lending is modelled monthly from 2001 in 40 series: three processing groups by nine census
divisions, and their totals. The number of loans fell 30%, 21% and 20% in 2008, 2009 and 2020. Their average size
moved up in steps, by 21% and 36% in 2010 and 2011 and by 18% and 20% in 2020 and 2021, the years of the higher
loan limit and of the fee waivers (Figure 12B; [programme events](docs/loan_book_programme_events.md)). Loans made
under preferred-lender processing are three quarters of the balance.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure12-dark.svg">
  <img src="figures/figure12.svg" alt="Three panels: forecast over recorded balance 24 months ahead at 29 half-yearly origins for the registered macro volume model, for a volume forecast that follows recent lending and for the balance's own two-year trend; the number of new loans per year and their average size, 2001 to 2025, indexed to 2007; the forecast of the balance from 2026-09 to 2028-12 frozen for scoring, with the 10% to 90% range of its past errors, beside the trend and no change." width="100%">
</picture>

**Figure 12. A forecast that follows recent lending is inside the band as often as the balance's own trend; loan
size moved in steps while the number of loans fell in downturns; the frozen forecast with the spread of its past
errors.**
<details><summary>Notes</summary>

All three panels show work specified after the registered results had been seen. Panel A: forecast ÷ recorded balance 24 months after each of 29 origins (the eight registered Decembers, seven even-year Decembers and fourteen Junes), with the registered hazards and the registered macro volume model, the same hazards with the mean of exponential smoothing and the drift model for volume, and the book balance at the origin plus its change over the previous 24 months; the band is ±10% and the legend counts the origins inside it. The windows overlap, so the 29 are not independent. Panel B: new loans by calendar year of first disbursement, number and average size, 2007 = 100; the shaded years are 2008–2009 and 2020; the notes mark the rise of the loan limit from $2m to $5m (2010) and the fee waivers and 90% guarantee of 2020–21; the dates coincide, and no test of cause was run. Panel C: the forecast frozen on 2026-12-02 under the Fed baseline, the trend and no change; the shaded band is the forecast times the 10% and 90% points of recorded ÷ forecast over the 29 back-test origins at each horizon (the 24-month points beyond 24 months).
</details>

| Question | What the study supports | Evidence |
|---|---|---|
| The balance two years ahead | Runoff from the credit-loss hazards plus new lending from the mean of exponential smoothing and a seasonal ARIMA with drift, read beside the balance's own trend | Within 10% at 25 of 29 origins, as is the trend; 0.94 at 2024-06, where the trend is at 0.92; the first specification 19 of 29; with recorded lending 28 |
| How far off it can be | 5% low on average; recorded ÷ forecast between 0.96 and 1.16 two years ahead (10% and 90% points of 29 past errors) | Recomputed from earlier origins only, that range contained the outcome at 8 of 16 later origins, so it describes past errors and is not a probability |
| By processing group | The same method | Within 10% at 21, 25 and 24 of 29 origins for Express, Preferred and Standard/other loans; each group's own trend, on the same balance definition as its target, at 17, 25 and 19 |
| New lending under stress | A stated range, not a modelled response | Going into 2008–09 recorded lending was about 70% of the forecast; after the troughs of 2009 and 2020 it was 1.5 to 1.6 times the forecast. State unemployment explains loan counts in sample and does not improve a forecast |
| Loss dollars over two years | The loss rate on the existing book, from the hazard with approval-era effects; the lending forecast hardly matters | That hazard's forecast averages 1.02 of recorded over 29 origins (0.85 with dollars summed), where the registered one averages 2.2; loans made after the origin are 0.2–1.0% of recorded charge-off dollars |
| Dollars leaving the book | Open | Within 15% at 2 of 8 origins, the same as a run rate |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure13-dark.svg">
  <img src="figures/figure13.svg" alt="Three panels: forecast over recorded balance by quarter after the 2024-06 origin for the registered macro volume model, a volume forecast that follows recent lending and the balance's own trend; forecast over recorded 24-month new lending, in dollars and in number of loans, at quarter-end origins from 2006-12 to 2009-09 and from 2018-06 to 2020-06; forecast over recorded 24-month charge-off dollars at 29 origins for the registered hazard and for the hazard with approval-era effects." width="100%">
</picture>

**Figure 13. At an origin scored afterwards the forecast stayed inside the band; going into 2008–09 lending fell
well short of a forecast that follows recent lending; for loss dollars the hazard with approval-era effects is the one closer to recorded on average.**
<details><summary>Notes</summary>

Panel A: forecast ÷ recorded balance at each quarter-end after 2024-06, an origin that no earlier round had scored (window to 2026-06, recorded balance $128.3bn); the band is ±10%. Its window overlaps those of the origins 2022-12 to 2023-12. Panel B: forecast ÷ recorded US new lending over the next 24 months at quarter-end origins 2006-12 to 2009-09 and 2018-06 to 2020-06, dollars with the mean of exponential smoothing and the drift model and the number of loans with exponential smoothing, on a log scale; the band is ±25%. Above 1 recorded lending fell short of the forecast. Panel C: forecast ÷ recorded charge-off dollars of the book over 24 months at the 29 origins for the registered charge-off hazard and for the same hazard with approval-era effects, on a log scale; the band is ±25% and the legend counts the origins inside it.
</details>

**Scoring and monitoring.** At each quarterly SBA release a script scores the frozen forecast against bands fixed
now (new-loan dollars, counts and average size within 25%; the balance within 10%); a method outside its band twice
in a row is refitted, and no frozen number is edited. Replayed on the 29 back-test origins, the rule flagged each
of the method's four balance misses before the two-year mark with no false alarm, at a median of 15 months; the
bands on new lending flagged within a year
([report, §7.6](docs/loan_book_size_validation.md#76-round-3-all-origins-in-one-table-counts-and-loan-size-and-a-frozen-forecast) and §7.7).

<details><summary><b>The trend, stress and loss dollars: the detail behind the table</b></summary>

**As good as the trend, not better; by group, ahead in the two smaller groups.** The method does not beat the balance's own trend (mean absolute log
error 0.068 against 0.063; Diebold–Mariano p = 0.50), and both miss after the two downturns, when new-loan dollars
rose 72% (2009 to 2011) and 66% (2020 to 2021). The trend as first computed starts from the book without the loans first disbursed in the origin month, 2.4% of the balance on average, which its target counts. Put on the target's definition it is still inside the band at 25 origins, its error is 0.056, and it is the closer of the two at 20 of 29 origins (p = 0.17; `reports/p4x/r4_trend_same_definition.csv`). What the method adds is the split into runoff and new lending by processing group. It was inside the band more often than the group's own trend for Express (21 origins against 17) and Standard/other loans (24 against 19); for Preferred loans, three quarters of the balance, the two are level at 25 and the trend has the lower error (0.061 against 0.077). The drift model alone was inside the band at 27 origins; the method had been fixed beforehand, on the
12-month lending error, and the two cannot be told apart (p = 0.93).

**Under stress, a range and not a model.** The balance under the Fed's severely adverse scenario comes out higher
or lower than the baseline depending on the volume assumption
([report, §6](docs/loan_book_size_validation.md#6-part-4-projection-2026-10-to-2028-12)). A panel of 34 states gives a response in sample (about 5% fewer loans in a quarter than a year earlier for each point more rise in state unemployment), but used for forecasting it gave no gain over 18
origins and a larger error at the downturn ones. The stress case is therefore read from the record: lending at
about 70% of forecast going into a downturn like 2008–09, which lowers the 2028-12 balance of the registered
projection by about 12%, and up to 1.5 times the forecast after the trough.

**Loss dollars.** Loans made after the origin are 0.2% to 1.0% of the charge-off dollars recorded over the next 24
months, so the loss over that horizon is decided by the loss rate on the existing book. The hazard with
approval-era effects had the lower error (0.41 against 0.72) and its forecast averaged 1.02 of recorded (median 1.00; 0.85 with dollars summed), so for the nine quarters to 2028-12 the study uses its $1.92bn, not the registered hazard's $3.03bn; the choice was made after these errors were seen. The range from past errors is wide, $1.1bn to $4.6bn, and only a rough guide, since it applies the 24-month errors on the book at each origin to nine quarters of the whole book; carrying the last two years forward did as well.
</details>

**Limits.** The later rounds were designed with the registered results in view, on origins that overlap; every
origin but 2024-06 had been seen, and that one overlaps its neighbours. The counts describe the past. The frozen
forecast is the test still to come.

<details><summary><b>The first specification and its four rules (Figure 10)</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure10-dark.svg">
  <img src="figures/figure10.svg" alt="Three panels: forecast over recorded balance 24 months ahead at eight December origins with the registered volume model, with recorded volume and for the existing book alone; mean absolute log error of 12-month new-loan dollars for five volume methods; forecast over recorded exit dollars of the book for the hazard models and a run rate." width="100%">
</picture>

**Figure 10. The balance was missed mostly through new lending, where the macro volume model trailed exponential
smoothing; the dollars leaving the book were missed too, but move the balance little.**
<details><summary>Notes</summary>

Panel A: forecast ÷ recorded estimated balance 24 months after each December origin (2009–2023): the registered combination (the credit-loss hazards with the macro volume model), the same with recorded new-loan volume in place of the forecast, and the remaining balance of the loans on the book at the origin alone, as a ratio to its own recorded value; the band is ±10%, the pass band fixed in the plan, and the legend counts the origins inside it. Panel B: mean absolute log error of 12-month US new-loan dollars at 57 quarter-end origins for the five registered methods, reconciled across the 40 series. Panel C: forecast ÷ recorded dollars leaving the book over 24 months (payoffs and charge-offs at estimated balance) for the registered hazard model and for a run rate of the previous 24 months, on a log scale; the band is ±15%.
</details>

Eight December origins from 2009 to 2023 ([plan](docs/loan_book_plan.md), [one deviation](docs/loan_book_deviations.md)).

| Rule fixed in advance (24 months, macro inputs as later recorded) | Band, share of origins | Result | Met |
|---|---|---|---|
| 1. Exit dollars: the balance of loans that pay off or are charged off | 0.85–1.15 at 6 of 8 | 2 of 8 | No |
| 2. US new-loan dollars, macro volume model | 0.75–1.25 at 6 of 8 | 6 of 8 (5 of 7 under the plan's completeness rule as written) | Yes, after one deviation |
| 3. Estimated balance 24 months ahead | 0.90–1.10 at 6 of 8 | 4 of 8 | No |
| 4. Macro volume model against seasonal naive and exponential smoothing, 12 months, 57 origins | lower error than both, p < 0.05 against the better | error 0.158 against 0.142 and 0.115; p = 0.15 | No |

Rule 2 passed only after a deviation: the plan's data-completeness rule fired on ordinary month-to-month noise and
was replaced before any forecast was scored ([report, §2](docs/loan_book_size_validation.md#2-data-and-definitions)). It also passed with all
eight forecasts below recorded, which the count of origins inside the band does not show.

**The miss was in new lending, through loan size.** The registered volume forecast was up to 31% low; with recorded
lending in its place the balance is inside the band at 28 of 29 origins. The number of loans was forecast well
(1.04 of recorded over 24 months); their average size was not (0.81). The model's level is an average of earlier
years, and loan size had moved up in steps
([report, §4](docs/loan_book_size_validation.md#4-part-2-new-loan-volume) and [§5](docs/loan_book_size_validation.md#5-part-3-the-balance-24-months-ahead)).

**Runoff is still open.** The remaining balance of the loans on the book was within 10% at 7 of 8 origins, but the
dollars leaving it are only 14–40% of that balance, so the balance says little about the runoff model. Forecast
exit dollars were within 15% at 2 of 8 origins, the same count as a run rate
([report, §3](docs/loan_book_size_validation.md#3-part-1-runoff-of-the-book)).
</details>

<details><summary><b>Rounds 1 and 2: what was tried (Figure 11)</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure11-dark.svg">
  <img src="figures/figure11.svg" alt="Three panels: mean absolute log error of 12-month new-loan dollars for the registered macro model, the same without macro terms, with a growth term, and for exponential smoothing; forecast over recorded balance at fourteen June origins with the registered volume model and with a volume forecast that carries growth; forecast over recorded exit dollars at the same origins for three payoff forecasts." width="100%">
</picture>

**Figure 11. After the registered results: the volume model lacked a growth term; with one, the balance is inside
the band at two more of fourteen June origins interleaved with the December ones; exit dollars stay open.**
<details><summary>Notes</summary>

All three panels show work specified after the registered results had been seen. Panel A: the error of Figure 10B for the registered macro model, the same model without its macro terms, with a drift and no macro terms, with both (realised macro path, so not eligible for the choice), exponential smoothing, and the mean of smoothing and the drift model. Panel B: forecast ÷ recorded balance 24 months after fourteen June origins (2010–2023) with the registered payoff hazard and two volume forecasts; the band is ±10%. Panel C: forecast ÷ recorded exit dollars at the same origins for the registered payoff model, the second round's choice (commercial real estate price terms, and the payoff hazard scaled halfway toward the pace of the last 12 months) and a run rate; the band is ±15%. Each June window shares 18 of its 24 months with the neighbouring December windows on which the candidates were designed, and the volume choice used 12-month scores at these origins, so the June origins are not an independent test.
</details>

Each round was specified before it was run ([report, §7](docs/loan_book_size_validation.md#7-after-the-registered-results)). Removing the
macro terms from the volume model made its error slightly larger (0.168 against 0.158); adding a constant growth
term lowered it to 0.126, and with that term in no gain from the macro terms could be detected. The mean of
exponential smoothing and the drift model had the lowest error (0.113) and was chosen for volume. Forecasting new
lending as counts times loan size was tried in round 3 and not adopted (0.117 at best). For exit dollars, scaling
the payoff hazard halfway toward the pace of the last 12 months lowered the error, but on no set of origins did it
come within 15% at three quarters of them. Charge-offs of loans made after the origin stayed over-forecast, 2.1 to
2.8 times in dollars at the median with the best candidate.
</details>

<sub><b>Methods.</b> SBA 7(a) loan table, hold-out states, hazards and severity of the credit-loss study. Balances are estimated from a level-payment schedule on both the forecast and the recorded side. Eight December origins, every other year from 2009 to 2023, with non-overlapping 24-month windows. New-loan volume: 40 monthly series (three processing groups by nine census divisions, their margins and the US total) on 2001-01 onward; seasonal naive, 12-month mean, exponential smoothing, and a regression with seasonal ARIMA errors on four macro terms; MinT reconciliation; Diebold–Mariano test with the Harvey–Leybourne–Newbold correction. The last complete disbursement month is 2026-08 under the replaced completeness rule; under the plan's rule as written it is 2023-12 and the last origin cannot be scored. The 29 origins are the eight registered Decembers, the seven even-year Decembers 2010–2022 and the fourteen Junes 2010–2023; their 24-month windows overlap. Trend: the book balance at the origin plus its change over the previous 24 months. Stress: volume methods refitted at twelve quarter-ends 2006-12 to 2009-09; a panel of quarterly loan counts and unemployment rates for 34 states, 2002–2025.</sub>

## 5. Prepayment: sales were forecast well; new first liens were under-predicted by 26–30%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure5-dark.svg">
  <img src="figures/figure5.svg" alt="Three panels: predicted over actual hazard by split for sales and new first liens; predicted and actual 12-month termination by decile of predicted risk; odds ratio of the rate gap across specifications." width="100%">
</picture>

**Figure 5. The model ranks homes by exit risk, but undercounts new first liens in later months.**
<details><summary>Notes</summary>

Panel A: predicted ÷ actual monthly hazard of the logit by split, for sales and for refinances or other new first liens, with 95% intervals from a moving-block bootstrap over months (blocks of three). Panel B: predicted and actual share of 482,037 homes that sell or take a new first lien within 12 months of July 2024, by decile of predicted risk. Panel C: odds ratio of the monthly hazard per percentage point by which the market rate exceeds the rate when the home was bought (the lock-in gap), with county-clustered 95% confidence intervals; 1 means no change in odds.
</details>

LightGBM ranked sales far better in the training months (AUC 0.704 against 0.650); out of time the gap closed (0.642
against 0.639) and in hold-out states it was gone, so the interpretable logit is champion
([report, §5](docs/prepayment_model_development_and_validation.md#5-results)). Its pool-CPR tracking is not
distinctive (correlation 0.90, the same as a seasonal-naive forecast), so its value is in ranking homes and in the
stress response. Month by month on the same rows, LightGBM ranks sales better in all 26 training months but in only 9
of 12 later months, by 0.003 on average. Sales are calibrated in every split (1.04 predicted per recorded sale out of time). New first liens,
which mix rate refinances with cash-out and other new loans, are under-predicted by 30% out of time, and the gap was
already 20% before the September 2024 rate dip. New liens fall as the lock-in gap widens (odds ratio 0.89 per point;
0.87–0.93 in five of six specifications, 0.98 and not significant with a cohort-rate proxy). Clustering by month as
well as county leaves that interval unchanged; under a leave-one-month-out jackknife the market-rate level stays
significant with standard errors about twice as wide.

<details><summary><b>Why new liens were missed</b></summary>

**Why new liens were missed.** The training months were not empty of refinancing incentives: by the purchase-cohort
rate proxy, 1.15 million training property-months were at least a point in the money, yet they took new first liens
only about 5% faster than owners near the money (0.138% against 0.132% a month). The proxy assigns each home the market rate of its purchase month, which is wrong for the 61% of stayers with a usable rate whose lien is a refinancing before 2022, so it measures the incentive poorly. [Berger et al. (2021)](https://doi.org/10.1257/aer.20181857) show that the past rate path shapes the response to a rate cut, and [Andersen et al. (2020)](https://doi.org/10.1257/aer.20180865) that households differ in how quickly they act; both are candidate explanations, as is the event
definition, and a shortfall that began before the rate dip cannot be attributed to the dip alone. The design follows
the competing-risk tradition of [Deng, Quigley, and Van Order (2000)](https://doi.org/10.1111/1468-0262.00110) and the empirical prepayment function of [Schwartz
and Torous (1989)](https://doi.org/10.1111/j.1540-6261.1989.tb05062.x), without the borrower heterogeneity of [Stanton (1995)](https://doi.org/10.1093/rfs/8.3.677); loan-level rates would be needed to close
the new-lien finding.
</details>

<sub><b>Methods.</b> A 4% random sample of the 16,060,240 eligible owner-occupied homes gives 642,445 homes and 22,885,356 property-months (2022-05 to 2025-06). Cause-specific discrete-time logit hazards for sale and for refinance or new first lien, on all events and 10% of non-events with the King and Zeng (2001) intercept correction. Training in 41 jurisdictions to 2024-06; out of time 2024-07 to 2025-06; nine hold-out states fixed in advance. The published house-price index uses all months and states; refitted on an index built only from sales before the training cut-off and frozen there, every logit AUC and level moves by 0.003 or less (report, §5.7).</sub>

## 6. Under stress the prepayment model is usable only inside its training rates, and two findings stayed open after remediation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure6-dark.svg">
  <img src="figures/figure6.svg" alt="Three panels: change in average 24-month CPR under rate shocks for the logit and LightGBM; change under house-price shocks for the published and remediated logit against the closure bar; share of training property-months by LTV band." width="100%">
</picture>

**Figure 6. Three rate shocks left the training range, and the model barely responds to falling home prices.**
<details><summary>Notes</summary>

Panel A: change in the average annualised prepayment rate (count-based CPR) over 24 months against a base with rates flat at the June 2025 level (6.82%), for the logit and LightGBM, under rate shocks phased in over six months and under the realised rate path (observed to 2026-10, flat after); shaded rows end outside the 5.22–7.62% range of mortgage rates in the training months. The count-based CPR averages the hazard over the starting pool, so it is standardised to the starting composition. Panel B: change under house-price shocks for the published logit (two equity terms) and the remediated one (estimated LTV only); the dashed line is the closure bar fixed in the remediation plan. Panel C: share of training property-months by estimated loan balance as a share of home value.
</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure7-dark.svg">
  <img src="figures/figure7.svg" alt="Two panels: predicted over actual new-lien hazard by out-of-time month for the fixed and re-estimated logit against the closure band; mean absolute error of monthly pool CPR for six forecasts." width="100%">
</picture>

**Figure 7. Recent outcomes, not refits, reduced the pool error; monthly refits still missed new first liens.**
<details><summary>Notes</summary>

Panel A: predicted ÷ actual monthly new-lien hazard out of time for the remediated logit, fixed at June 2024 and re-estimated each month on data to t − 2; the band is the plan's closure range for the re-estimated model's pooled out-of-time ratio (with an error ceiling of 0.30 points), shown for reference against the monthly values. Panel B: mean absolute error of monthly pool CPR out of time, in percentage points, for six forecasts that use different information: fixed, re-estimated, rescaled by recent actuals, and last month's CPR carried forward.
</details>

A 200 bp cut raises the pool's prepayment rate by 1.25 points and a 200 bp rise lowers it by 0.85; three of the four
shocks end outside the training rates, where LightGBM is flat by construction (−0.18 at +200 bp). A 10% fall in house
prices barely moves prepayment (−0.008 points). A remediation plan with closure rules was hashed before any refit
([plan](docs/prepayment_model_remediation_plan.md)). Estimated LTV as the only equity term doubles the house-price
response but stays far below the bar, because almost no training months are above 80% LTV; re-estimating every month
leaves new-lien predicted ÷ actual at 0.71. **Neither finding closed.** Trailing three-month recalibration lowers the
pool error from 0.43 to 0.30 points and is kept as the monitoring control; carrying last month's CPR forward already
gets to 0.34, so most of the gain comes from using recent actuals. Weighting homes by their chance of still being in
the pool changes no stress result by more than 0.02 points.

<sub><b>Methods.</b> Six rate paths (the base, the realised path and four shocks) and three house-price shocks; homes rolled forward month by month; count-based CPR. Remediation: reproduction of the published model, four candidate specifications chosen on training months only against the published one, one scoring of the out-of-time window, walk-forward refits on data to t − 2.</sub>

## 7. Collateral: the vendor values were the weak link.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure8-dark.svg">
  <img src="figures/figure8.svg" alt="Three panels: median vendor value over sale price by quarter for four vendor fields; median error of the challenger blend and the best usable vendor out of time and in unseen states; monthly median error of the LightGBM challenger with the largest PSI of predictions and stable inputs." width="100%">
</picture>

**Figure 8. The blend's advantage over the vendor depended on the period, and the LightGBM challenger's error rose without a PSI alert.**
<details><summary>Notes</summary>

Panel A: median ratio of each vendor value field to the recorded sale price, by quarter of sale, for 2.4 million arm's-length resales. Panel B: the challenger blend's median absolute percentage error minus that of the best usable vendor value, on the sales both cover, with 95% county-cluster bootstrap intervals: out of time (2024-07 to 2025-08) and in nine states the challengers never saw, over all months and before and after July 2024. Panel C: monthly median absolute percentage error of the LightGBM challenger out of time, the outcome trigger (calibration-window error plus 1.5 points, two months in a row) and the largest PSI of its predictions and of the inputs not expected to shift; six inputs that shift by design are excluded.
</details>

Lenders use vendor home values as collateral and verification inputs. One vendor AVM sits 32% below sale prices
(median value ÷ price 0.684); another vendor's "estimated value" tracks the recorded sale price too closely to be a
value known before the sale (median ratio 1.00 through 2024Q3), which would be target leakage, the same kind of finding
as the revised loan term in section 1 ([report](docs/avm_champion_challenger_validation.md#2-vendor-due-diligence-champions)).
Out of time the challenger blend has a median error of 11.4% against 16.3% for the best usable vendor, each on its own
coverage (on the 454,526 sales with both vendor fields the difference is −5.5 points, 95% CI −6.6 to −4.3); in nine
states it never saw there is no measurable difference over all months (12.2% against 12.0%), and the blend's figure
moves to 12.3–12.7% with other values of the attention network's untrained unseen-state embedding. Over a 14-month back-test, PSI of the predictions and stable inputs stayed at or
below 0.012 while the LightGBM challenger's median error rose from 11.1% to 12.9%; an outcome trigger first crossed its
threshold in May 2025 and, under its two-month rule, fired in June. A change of place the input statistics do see: scored as one batch, the nine unseen states put six stable inputs above the 0.25 alarm. The
LightGBM challenger is packaged as a FastAPI scoring service with a PSI endpoint and its tests ([`service/`](service));
its container image is built and tested on every push.

<details><summary><b>Robustness checks and test design</b></summary>

Re-run on the 38
jurisdictions that pass the price-disclosure screen, the results hold (10.7% against 16.4% out of time; 11.9% against
12.0% in unseen states). The challenger's 80%
intervals cover 77.5% out of time. Two results did not survive the robustness checks: the unseen-state
comparison splits by period (on the same sales, the vendor was as good or better while its 2022 values were current, +2.4 points
with a 95% interval of −0.01 to +4.43, and the challenger better out of time, −6.1 points, −7.8 to −4.2), and sorting sales into price tiers by a value known before the sale removes most of the vendor
AVM's minority-share gap and of the extreme bottom-decile error
([report, §9](docs/avm_champion_challenger_validation.md#9-robustness-checks)).

**Measurement and test design.** The vendor failures are measurement problems in third-party data: a value fixed years before the sale, and a
value that tracks the sale price. The two results that did not survive are evaluation-design problems: a comparison
that mixed vendor vintages, and price tiers that sort on the outcome. Studies of assessment gaps, such as
[Avenancio-León and Howard (2022)](https://doi.org/10.1093/qje/qjac009) for property taxes, depend on how values are compared with prices; here the measured
gap of a vendor AVM on the same sales moves from −0.061 to −0.010 log points, no longer significant, when tiers are
built on a value known before the sale (−0.091 on all sales with realised-price tiers). These are tract-level comparisons, not tests of any lending decision.
</details>

<sub><b>Methods.</b> 2,418,184 arm's-length resales (2022-05 to 2025-08, 49 states and DC; a price-disclosure screen meant to drop states where fewer than 90% of resales carry a price did not bind, and without the 12 states that fail it the out-of-time result is 10.7% against 16.4%); training to 2024-03, calibration 2024-04 to 06. Hedonic OLS, LightGBM on 33 features, a PyTorch neighbour-attention network over the 32 nearest comparable sales, and their equal-weight blend. Conformalized quantile intervals; county-cluster bootstrap; PSI against the training window, excluding six inputs that shift by design.</sub>

## 8. Discussion: what earlier work predicts, and what these data add

**The misses are shifts in the level.** The largest ones are dated. From December 2019 the champion forecast 7.7 times the charge-off dollars of April 2020 to December 2021 (6.5 times the count), the months in which SBA made borrowers' payments. The macro
volume model was up to 31% low after loan size stepped up in 2010–11 and 2020–21. In the unseen states the vendor
value was as good as the challenger while its 2022 vintage was current and 6 points worse on later sales. This is
the failure [Clements and Hendry (1996)](https://doi.org/10.1002/(SICI)1099-1255(199609)11:5%3C475::AID-JAE409%3E3.0.CO;2-9) describe, a move in the level of the series that the slopes of the model cannot follow, and the fixes that worked resemble the devices they and [Castle, Clements, and Hendry (2015)](https://doi.org/10.1016/j.ijforecast.2014.11.002) study: trailing recalibration rescales the forecast to recent outcomes, a level correction akin to an intercept correction, and exponential smoothing and the drift model follow the latest level. Their known cost appeared as well: a forecast that follows the level turns only
after the series has. Both balance forecasts missed after the troughs of 2009 and 2020, when new-loan dollars rose
72% and 66%.

**A tie with a simple method is the usual result, even when the model is given the future.** The back-tests hand
each model the macro path as later recorded, as [Meese and Rogoff (1983)](https://doi.org/10.1016/0022-1996(83)90017-X) did for exchange-rate models, and with the same outcome:
the realised path moved the 24-month loss forecasts by less than 3% at six of eight origins (five with a lag fix), and in the volume
model no gain from the macro terms could be detected once a growth term was in. The volume method is an
equal-weight mean of two simple models (exponential smoothing as in [Hyndman et al. (2002)](https://doi.org/10.1016/S0169-2070(01)00110-8) and a seasonal ARIMA with drift,
reconciled across the 40 series as in [Wickramasuriya, Athanasopoulos, and Hyndman (2019)](https://doi.org/10.1080/01621459.2018.1448825)), a combination of forecasts as [Bates and Granger (1969)](https://doi.org/10.1057/jors.1969.103) proposed, here with equal weights, which estimated weights have rarely improved on ([Stock and Watson 2004](https://doi.org/10.1002/for.928); [Smith and Wallis 2009](https://doi.org/10.1111/j.1468-0084.2008.00541.x)). The SBA studies are built up from loan records, not from bank totals, but they share the limit of the top-down models of bank losses built on public data ([Covas, Rump, and Zakrajšek 2014](https://doi.org/10.1016/j.ijforecast.2013.11.003); [Hirtle et al. 2016](https://doi.org/10.1016/j.jbankfin.2015.09.021); [Kapinos and Mitnik 2016](https://doi.org/10.1007/s10693-015-0228-8)): a short public history. What loan-level
data add is the breakdown of a forecast and its error: by processing group the method was inside the band at 21,
25 and 24 of 29 origins, against 17, 25 and 19 for each group's own trend on the same balance definition (for Preferred loans the trend had the lower mean error).

**The flexible model did not fix the level.** LightGBM's edge in ranking sales went from 0.054 to 0.003 out of time, as [Hand (2006)](https://doi.org/10.1214/088342306000000060) expects when the population moves between fit and use. For charge-offs it kept the edge (AUC 0.737 against 0.681) and over-predicted less, but still 2.4 times the recorded count, against 2.8 for the logit. [Fuster et al. (2022)](https://doi.org/10.1111/jofi.13090) find gains from machine learning in mortgage default prediction; here the gain was mainly in ranking, and neither model met the level rule.

**From states to the total.** Across 34 states a point more rise in unemployment over a year goes with about 5% fewer loans in a quarter than a year earlier,
with or without quarter effects. Used to forecast, the coefficient gave no gain over 18 origins and a larger
error at the downturn ones. There are two readings, and the data cannot separate them: the relation is not stable
enough to forecast with, or what moves all states together is not what sets one state apart from another
([Nakamura and Steinsson 2018](https://doi.org/10.1257/jep.32.3.59); [Chodorow-Reich 2020](https://doi.org/10.1016/j.jedc.2020.103875)).

**Ranges from past errors were too narrow.** The 10% to 90% range of the balance forecast's past errors, an
interval of the kind [Williams and Goodman 1971](https://doi.org/10.1080/01621459.1971.10482340) proposed, held the outcome at 8 of 16 later origins when recomputed from earlier
origins only; it should hold about 13. [Chatfield (1993)](https://doi.org/10.1080/07350015.1993.10509938) lists why such intervals come out too narrow. The lifetime loss
shows the same thing in another form: three revised models differ by a point and the severe scenario moves each
by about half a point or less. The comparison across models is this study's own; [Guerrieri and Welch (2012)](https://www.federalreserve.gov/pubs/feds/2012/201249/201249abs.html) found the uncertainty bands of bank charge-off forecasts wide enough that baseline and stress paths were hard to tell apart for much of the horizon, and [Chae et al. (2018)](https://doi.org/10.17016/FEDS.2018.020) show a mortgage
allowance moving with one modelling choice, the assumed path of house prices. Hence the range across models in
section 3 and the stated range for stress in section 4.

**What eight windows can show.** If the origins were independent, with the same chance of a pass each time, a rule of six in eight would be passed 14% of
the time by a forecast that is inside its band half the time, and failed 32% of the time by one that is inside
three times in four. The pass counts in sections 1 to 6 should be read with that in mind, and so should the fixes:
each round was designed after the last ([Harvey 2017](https://doi.org/10.1111/jofi.12530)), on origins that overlap. The tests that compare two forecasts
allow for overlapping horizons ([Diebold and Mariano 1995](https://doi.org/10.1080/07350015.1995.10524599); [Harvey, Leybourne, and Newbold 1997](https://doi.org/10.1016/S0169-2070(96)00719-4)); a count inside a band does not, and it can hide a one-sided
error: the one loan-book rule that passed did so with all eight forecasts below recorded.

**What these data add.** None of the mechanisms is new. The reports add each one measured in loan data, with the
test, the failure and the limit on use written down; a field in a public loan file that leaks the outcome, with
the check that shows it; a like-for-like comparison of model choice and scenario in a lifetime loss; and a
forecast frozen with its scoring rule before the outcomes exist. Full references:
[docs/references.md](docs/references.md).

<details><summary><b>What is not explained, the causes of the misses, and how the reports tell them apart</b></summary>

**What is not explained.** The loss model follows [Glennon and Nigro (2005)](https://doi.org/10.1353/mcb.2005.0051), who fitted a discrete-time hazard to SBA 7(a) loans.
[Rajan, Seru, and Vig (2015)](https://doi.org/10.1016/j.jfineco.2014.09.012) trace their model's failure to a change in how lenders used soft information; the SBA forecasts also
deteriorate across cohorts, and these data cannot say why the cohorts changed. [Demyanyk and Van Hemert (2011)](https://doi.org/10.1093/rfs/hhp033) document vintage effects in
loan quality; the approval-era effects here are a conditional analogue. [Das et al. (2007)](https://doi.org/10.1111/j.1540-6261.2007.01202.x) and [Duffie et al. (2009)](https://doi.org/10.1111/j.1540-6261.2009.01495.x) find default clustering
beyond observable covariates; the SBA write-offs also cluster, but batched posting and a common shock to borrowers
cannot be separated in these records. [Berger et al. (2021)](https://doi.org/10.1257/aer.20181857) show that the past rate path shapes the response to a rate cut, one
candidate reading of the missed new liens.

**Causes.** A failure can have more than one cause, so each is listed under its main one, with the second in brackets where it
applies. Correct code and data are a precondition, not a cause; implementation issues found while maintaining the
studies are logged in the findings and fixed.

| Possible cause | Where it shows up here | How the reports tell it apart | Would more data of the same kind fix it? |
|---|---|---|---|
| Measurement: a field does not record what its name says, or records it late | Loan term revised after default; write-offs posted in batches; the vendor "interest rate" is a market-rate lookup; a vendor value that tracks the sale price; September 2026 payoffs not yet recorded; a purchase-cohort rate proxy that measures the refinancing incentive poorly | Compare the field across final outcomes or against an independent record; refit without it | No; the field has to be audited, dropped or redefined |
| Regime change: the process generating the data changed between fit and forecast | SBA paid borrowers' loans in 2020–21; safer loans after the crisis (also specification); vendor values of a 2022 vintage | Results with and without a documented overlay; the same comparison split by period | No; it needs an explicit assumption, an overlay or a refit after the change |
| Missing support: the data lack the episode the forecast needs, or cannot separate two effects | One downturn in 2006–2019; three of four rate shocks outside the training rates; almost no homes above 80% LTV; approval era, loan age and calendar time overlap | Count the training observations in the region the forecast needs | Only with time, or with variation the data lack (more cycles, state-level macro, loan-level rates) |
| Evaluation design: the test, not the model, produces the result | Price tiers sorted on the realised price; an unseen-state comparison that mixed vendor vintages; overlapping backtest origins | Change only the test: same homes with different tiers, same dates in both comparisons | Fixed by redesigning the test, as the reports do where they can |
| Specification: the model is wrong about something the data could show | Cohort quality absorbed by the macro term (also regime change); no frailty or borrower heterogeneity | Add the term and re-test out of time | Partly: approval-era effects halve the unemployment coefficient and cut the error by a third to a half |
</details>

## 9. From question to monitoring

Each study follows the same path, and the reports are laid out along it. Their structure is that of the 2011
supervisory guidance on model risk management (SR 11-7), since replaced by SR 26-2 / OCC Bulletin 2026-13 (April
2026).

| Step | What was done | Where |
|---|---|---|
| Question and intended use | A use (an allowance input, a two-year balance, a prepayment speed, a collateral benchmark) and a plan that fixes outcome, sample, splits and pass rules before fitting | [credit-loss plan](docs/credit_loss_plan.md), [loan-book plan](docs/loan_book_plan.md), [prepayment remediation plan](docs/prepayment_model_remediation_plan.md) |
| Data exploration | Fields are checked against outcomes before use: a loan term revised after default, a vendor value that tracks the sale price, recent months not yet fully recorded | [credit loss, §2](docs/credit_loss_cecl_validation.md#2-what-the-data-record); [loan book, §2](docs/loan_book_size_validation.md#2-data-and-definitions); [valuation, §2](docs/avm_champion_challenger_validation.md#2-vendor-due-diligence-champions) |
| Model selection | Champion and challenger under a replacement rule set in advance: the logit stayed over LightGBM in both hazard studies; five volume methods compared at 57 origins; a blend against vendor values | Sections 1, 4, 5 and 7 |
| Validation | Later periods, nine hold-out states, back-tests at fixed origins, stress inside and outside the training range, robustness checks; 53 findings logged with severity and status | The four reports; section 10 |
| Deployment | The valuation challenger as a FastAPI scoring service with a PSI endpoint, its container image built and tested on every push; the balance forecast as a frozen table with a script that scores it at each SBA release | [`service/`](service); `scripts/81_p4x_score.py` |
| Monitoring | Outcome triggers beside drift statistics; bands and a two-in-a-row refit rule fixed before the outcomes exist | Sections 2, 4, 6 and 7; [loan book, §7.6](docs/loan_book_size_validation.md#76-round-3-all-origins-in-one-table-counts-and-loan-size-and-a-frozen-forecast) |
| Use | Limits on use by model, and a guide for readers who do not build models | Section 10; [guide](docs/user_guide.md) |
| Documentation | Four validation reports, plans with hashes, deviation logs, and tests that tie each headline number to a table | [The studies](#the-studies) |

Each study was scored on a period later than the one it was fitted on and reports nine hold-out states; the pass
rules, and what was adopted under them, differ.

<details><summary><b>Test design, pass rules and adoption, study by study</b></summary>

| | Credit loss | Loan-book size | Prepayment | Home valuation |
|---|---|---|---|---|
| Out of time | Fit 2006–2019 (validation 2018–19), scored 2020-01 to 2026-09; the window was reused across three remediation rounds | Models refitted at each of eight December origins, 2009–2023, and scored on the next 24 months; 29 half-yearly origins in the later rounds and one more scored afterwards; volume methods also at 57 quarter-end origins | Train to 2024-06, scored 2024-07 to 2025-06; an index known at the training cut-off gives the same logit results | Train to 2024-03, calibration 2024-04 to 06, scored 2024-07 to 2025-08; index frozen at 2024-06 |
| Geography | Nine hold-out states, never fitted | All states in the rules; the nine hold-out states reported beside them | Nine hold-out states; spatial and spatial × out-of-time cells | Nine hold-out states, all months |
| Pass rule | Backtests within ±25% (0.75–1.25); out of time and monitoring trigger 0.80–1.25; champion replacement needs 0.90–1.10 | Exit dollars within ±15%, new-loan dollars ±25%, balance ±10%, each at 6 of 8 origins; the macro volume model must beat both benchmarks (Diebold–Mariano p < 0.05) | Remediation closure: new-lien predicted ÷ actual ≥ 0.85 at fixed origin, 0.90–1.10 re-estimated | None set in advance |
| Adoption | Nothing adopted outside the rules | Nothing adopted under the rules; the projection uses the plan's fall-back benchmark for volume. A combination recommended after the results does not beat the balance trend and is frozen for scoring, with a script that scores it at each SBA release | Champion by judgement; remediated spec proposed outside the plan and labelled as such | No adoption decision |
| Pre-registration | Plan and each round hashed before running | Plan written and hashed before results; one deviation, which decides the one rule met; four later rounds specified before running and reported apart | Remediation plan hashed before refitting | None |
</details>

The plans, their hashes and the results are published together, so a hash shows that a plan has not changed since
its first run; it cannot show a reader that the plan came first.

## 10. What the findings mean for use

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure9-dark.svg">
  <img src="figures/figure9.svg" alt="A count of all findings by severity and status, then three tables: the sixteen findings of the credit-loss model, the ten of the prepayment model and the ten of the home-valuation study, with severity and status." width="100%">
</picture>

**Figure 9. Open findings limit how each model can be used.** Severity and status are read from the findings logs
([credit loss, §12](docs/credit_loss_cecl_validation.md#12-findings-log); [prepayment, §7](docs/prepayment_model_development_and_validation.md#7-findings-log); [valuation, §8](docs/avm_champion_challenger_validation.md#8-findings-log-and-use-limits)),
which give the evidence and remediation for each; the labels are shortened. The three logs hold thirty-six findings,
twenty-five of them open. The loan-book study adds seventeen (nine open, eight for information), listed in
[its report, §8](docs/loan_book_size_validation.md#8-findings-log). The codes below are the IDs in those logs.

What follows for use:

- **The lifetime loss is a range across models**, to be reported with the cohort effect and the reversion assumption
  stated, and it rests on a history with one downturn (credit loss L2, L5, L10, L14, L16).
- **When policy changes borrowers' payments, the macro terms mislead**, as in 2020–21 (L3). An overlay then needs an
  owner, a size, an expiry and the evidence that would remove it.
- **Drift statistics were not enough.** In the loss and the valuation studies the drift statistics missed errors that
  an outcome trigger caught (L6, V5); a stable input distribution does not show the level is still right.
- **Two strong predictors may not have been known at decision time.** A loan term that appears to have been revised after default and a vendor value that tracks the sale price both looked like strong predictors; when each was recorded cannot be verified, so both were left out (L1, V2).
- **Stress results hold only inside the training range**, and the prepayment model does not support house-price
  stress (F9, F10).
- **The balance and the loss rate are separate forecasts, and the balance turns on new lending.** Two years ahead,
  new loans were 38–45% of the SBA balance. A forecast that follows recent lending matched the balance's own trend
  and did not beat it; its past errors give a range and not a probability, and under stress new lending is a stated
  range (LB1, LB3, LB4, LB13–LB15).

## Conclusions and limits

- **Ranking and level are separate claims.** Both hazard models kept ranking loans or homes out of time and missed a level that a bank would book or monitor; the book-size and valuation studies tested totals and errors, and missed in level too. The data hold many loans and few periods, and the levels moved
  with dated events: payment relief, changes in programme terms, a vendor's ageing values.
- **Following recent outcomes did as well as modelling the economy.** Recalibration, exponential smoothing, a trend and a flat rate matched or beat the fixed models with macro terms, as in the forecasting literature. What
  the loan-level models added was the breakdown by loan, cohort and processing group.
- **Uncertainty belongs in a range, and outcomes have to be monitored.** Model choice moves a CECL-style lifetime
  loss more than the Fed's severely adverse scenario, and the range of the balance forecast's past errors held half
  of the later outcomes. An outcome trigger caught errors that input drift statistics missed, and a field revised
  after the outcome passed for a strong predictor.
- **Book size.** The balance two years ahead turns on new lending, about two fifths of it. A forecast that follows
  recent lending, added to the hazards' runoff, was within 10% at 25 of 29 origins, matches the balance's own
  trend and runs 5% low; the dollars leaving the book stay open. A forecast of $139.1bn for 2028-12 is frozen and
  will be scored as SBA publishes later quarters.
- **Limits.** The data are public SBA records and licensed property records, not a lender's portfolio, so nothing
  here is evidence about a bank's allowance. Prepayment is proxied by sales and new liens, and the credit-loss
  history contains one downturn. Backtest origins overlap and apply fixed specifications to realised, revised data.
  The remediation rounds, and the loan-book rounds after the registered results, were designed with earlier results
  in view, so their counts are descriptive; in the loan-book study one origin was scored afterwards, and the
  forecast frozen on 2026-12-02 is its test on dates not yet seen. Balances there are estimated from a schedule, not
  recorded.
- **Outside the studies.** Operational losses, recoveries, pricing and the allocation of capital are not covered. A
  stress increment such as the one in section 3 is where capital work would start, and here it is smaller than the
  difference between models.

## The studies

| Study | Question | Report | Code |
|---|---|---|---|
| Credit loss and lifetime expected loss | When are small-business loans written off, how much is lost, and does a scenario-based lifetime loss estimate hold up out of time? | [validation report](docs/credit_loss_cecl_validation.md), [plan](docs/credit_loss_plan.md), [deviations](docs/credit_loss_deviations.md) | `scripts/40`–`47`; checks `42e`, `48`–`59` |
| Loan-book size | How well can the balance of the SBA book be forecast 24 months ahead from runoff and new-loan volume? | [validation report](docs/loan_book_size_validation.md), [plan](docs/loan_book_plan.md), [deviation](docs/loan_book_deviations.md), [programme events](docs/loan_book_programme_events.md); after the registered results: [round 1](docs/loan_book_followup_round1.md), [round 2](docs/loan_book_followup_round2.md), [round 3](docs/loan_book_followup_round3.md), [round 4](docs/loan_book_followup_round4.md), [record](docs/loan_book_followup_record.md) | `scripts/60`–`66`; later rounds `70`–`82` |
| Guide to use | Which number serves which purpose, how far off each has been, and what to check each quarter, for readers who do not build models | [guide](docs/user_guide.md) | |
| Prepayment hazard model | How fast do homes terminate their mortgage through sale or a new first lien in 2022–25, and how far can a model of it be trusted out of time, out of state and under stress? | [development and validation](docs/prepayment_model_development_and_validation.md) | `scripts/04`–`09`, `16`, `17`, `21`, `22`; checks `34`–`38` |
| Remediation of two prepayment findings | Can the two most consequential open findings be closed under rules fixed before any refit? | [plan](docs/prepayment_model_remediation_plan.md); §9 of the report | `scripts/31`–`33` |
| Home-valuation models | How accurate, current and even-handed are vendor home values against recorded sale prices, and can a challenger beat them out of time and out of geography? | [champion–challenger validation](docs/avm_champion_challenger_validation.md) | `scripts/10`–`15`, `23`, `24`; checks `25`–`29`; `service/` |

## Data sources and terms

| Data | Use | Terms |
|---|---|---|
| SBA 7(a) FOIA loan files as of 2026-09-30 (FY2000 onward) | credit-loss and loan-book studies | U.S. Government Works. Downloaded by `scripts/00_download_sba.sh` and checked against `reports/p3/SHA256SUMS.txt`; SBA replaces the files each quarter. |
| Federal Reserve 2026 supervisory scenarios (historic, baseline, severely adverse) | macro inputs of the credit-loss and loan-book studies | Public; same script. |
| Licensed property, deed, lien and household records from three commercial vendors (Vendor A, B and C) | prepayment and valuation studies | Obtained for academic research under a data-use agreement. **No data are published and none can be redistributed**; only code and aggregate results are shown, for research use. The vendors are not named because the studies report findings about their products. |
| Freddie Mac PMMS, 10-year Treasury, unemployment, FHFA California HPI (FRED); Census tract attributes | prepayment and valuation studies | Public; `scripts/00_download_fred.sh`. |

**Research use only, not commercial.** No record-level data are in this repository. `reports/` holds aggregate tables only (no identifiers, no table with
more than 2,000 rows; a test checks this). The SBA files name borrowers; their names and addresses are dropped when
the loan table is built and never leave the working folder. The licensed records were modelled on working tables
without names or street addresses; the step that builds them is not published.

## Repository layout

```
docs/       the four validation reports, the three analysis plans, the deviation logs, the loan-book follow-up record, a guide to use and the references
reports/    aggregate tables and figures behind the reported results (p3 credit loss, p4 loan book, p4x loan-book follow-up, p1 prepayment, p1/remediation, p2 valuation)
figures/    Figures 0 to 13 (SVG with dark-mode versions, and PNG), and the script and shared style that draw them from reports/
scripts/    numbered pipeline: 04-29 prepayment and valuation, 31-38 remediation and checks, 40-59 credit loss, 60-66 loan book, 70-82 loan-book follow-up
src/mval/   shared code: hazard designs, metrics, amortization, macro inputs, valuation statistics, loan-book reconciliation, projection and scoring
service/    FastAPI scoring service with PSI monitoring, and its tests
tests/      tests that run anywhere (CI)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r service/requirements.txt scipy statsmodels matplotlib
python figures/make_figures.py
```

This is enough for the tests and Figures 0 to 13. The credit-loss study reruns end to end from public data:
`scripts/00_download_sba.sh`, then scripts 40 to 47 in order and the checks 42e and 48 to 59 (`requirements.txt` lists
the packages). Set `LEGACY_FILTERS = True` in `scripts/40_p3_build.py` to rebuild the loan table exactly as for the
published tables. The loan-book study reruns from the same public data once the credit-loss scripts 40 to 48 have run:
scripts 60 to 66 in order (61b after 61), then scripts 70 to 83 with the arguments listed in the report's "Reproduce"
section; it needs `statsforecast`, which `requirements.txt` lists. Scripts 04–17, 21–29 and 31–38 re-estimate or check the prepayment and valuation studies from the
licensed working tables (`MVAL_WORK`) and cannot run from a clone; they are published so the method can be read and
reviewed line by line.

## Tests

```bash
pytest tests service/tests -q
```

The tests need none of the data. They check the headline numbers in this README and the four reports against
the tables in `reports/`, the hashes of the three analysis plans, that the hazard estimator recovers known coefficients
on simulated data, and that no table in `reports/`
is large or carries an identifier column. They run on every push (see the badge above), and a second job builds the
service's container image and runs the service tests inside it.

<details><summary><b>What else the tests cover</b></summary>

They also check the amortization, survival and macro-reversion arithmetic (including that the scenario changes
follow the levels), the metric and PSI arithmetic (including inputs with missing values), and the scoring service on a fixture model. For the loan-book study they
also check on simulated inputs that the segment hierarchy covers every state once, that reconciled forecasts add up,
the Diebold–Mariano statistic, the balance arithmetic and the two-in-a-row scoring rule; one further test overwrites every month after a forecast
origin with noise and checks that the volume forecasts do not change (it needs the working volume table and is
skipped without it). One service test needs the real
model and is skipped in CI. Most numeric tests compare the text with
tables already written, so they catch a misquoted number, not an error in the pipeline that wrote the table.
</details>

## License

Code in `src/`, `scripts/`, `figures/`, `service/` and `tests/` is released under the MIT License (see `LICENSE`).
Files in `reports/p1/`, `reports/p2/` and the prepayment and valuation reports are derived from licensed data and are
shared for non-commercial research and review only; the credit-loss and loan-book tables derive from public SBA data.

## Notes

Developed with an AI-assisted coding workflow. The research questions, analysis plans and interpretation of results
were led by the author. All results are reproducible from the scripts, the public data and the licensed working
tables; the aggregate tables behind the reported results are in `reports/`.

## Latest version

Results as of 2026-12-03. The loan-book study was added in December 2026 (plan hashed 2026-12-01; later rounds
2026-12-02, with a forecast to 2028-12 frozen that day for scoring at later SBA releases; the trend benchmark measured on the balance definition of its target, 2026-12-03). The credit-loss results are as of 2026-11-19, and the prepayment and valuation results as of 2026-11-19 with three checks added on 2026-12-03 (the rank of one sensitivity design, LightGBM at a fixed number of trees, and the prior-sale segment on the feature's own condition). Model training and data
processing are updated over time and the results re-run, so figures can differ from earlier summaries of this work. Changed figures carry an update note in the reports.
