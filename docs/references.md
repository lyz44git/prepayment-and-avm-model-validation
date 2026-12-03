# References

These are the works cited in the README and the four reports. Each entry was checked against bibliographic records
(authors, journal, volume, pages, DOI) on 2026-11-20, and the entries added with the loan-book study on 2026-12-02. The note after each entry says how this repository relates to
the work. It describes the work only by its stated aim or main finding and does not attribute this repository's results to it.

## Default and loss models

- Shumway, Tyler. 2001. "Forecasting Bankruptcy More Accurately: A Simple Hazard Model." *Journal of Business* 74 (1): 101–24. https://doi.org/10.1086/209665.
  — A discrete-time hazard estimated as a logit on firm-periods. The credit-loss and prepayment models here are
  cause-specific versions of the same estimator.
- Campbell, John Y., Jens Hilscher, and Jan Szilagyi. 2008. "In Search of Distress Risk." *Journal of Finance* 63 (6): 2899–2939. https://doi.org/10.1111/j.1540-6261.2008.01416.x.
  — A dynamic logit model of failure with accounting and market variables, from the same estimator family.
- King, Gary, and Langche Zeng. 2001. "Logistic Regression in Rare Events Data." *Political Analysis* 9 (2): 137–63. https://doi.org/10.1093/oxfordjournals.pan.a004868.
  — Sampling all events and a fraction of non-events, with a correction to the intercept. Both hazard studies use this
  design. Each binary fit keeps all its events and a known share of non-events (5% of loan-months by hash in the SBA study, 10% by random draw for each cause in the prepayment study) and corrects its intercept with its own rate.
- Das, Sanjiv R., Darrell Duffie, Nikunj Kapadia, and Leandro Saita. 2007. "Common Failings: How Corporate Defaults Are Correlated." *Journal of Finance* 62 (1): 93–117. https://doi.org/10.1111/j.1540-6261.2007.01202.x.
  — Corporate defaults cluster more than a model with observable default intensities and the doubly stochastic
  assumption allows. The paper's test cannot tell contagion, frailty and misspecified intensities apart. The SBA
  write-offs also cluster, but administrative batching of write-offs and a common shock to borrowers would both
  produce that pattern, and these records cannot separate the two.
- Duffie, Darrell, Andreas Eckner, Guillaume Horel, and Leandro Saita. 2009. "Frailty Correlated Default." *Journal of Finance* 64 (5): 2089–2123. https://doi.org/10.1111/j.1540-6261.2009.01495.x.
  — In US public non-financial firms, an unobserved common factor (frailty) explains default clustering beyond
  observable covariates. A frailty term is a candidate extension of the credit-loss model and is not attempted here.
- Demyanyk, Yuliya, and Otto Van Hemert. 2011. "Understanding the Subprime Mortgage Crisis." *Review of Financial Studies* 24 (6): 1848–80. https://doi.org/10.1093/rfs/hhp033.
  — Loan quality by origination vintage, after adjusting for borrower and loan characteristics and macro conditions.
  The approval-era effects here are an analogue, but they are conditional associations: with age, period and cohort
  overlapping, they do not measure underwriting quality.
- Rajan, Uday, Amit Seru, and Vikrant Vig. 2015. "The Failure of Models That Predict Failure: Distance, Incentives, and Defaults." *Journal of Financial Economics* 115 (2): 237–60. https://doi.org/10.1016/j.jfineco.2014.09.012.
  — A default model fitted in a period of low securitization under-predicts defaults in a period of high securitization, especially where soft information mattered more, because lenders' changing use of soft information
  alters the data-generating process. In the SBA data, forecasts also deteriorate across cohorts. The SBA data do not
  observe soft information, so they do not identify why the cohorts changed.
- Fuster, Andreas, Paul Goldsmith-Pinkham, Tarun Ramadorai, and Ansgar Walther. 2022. "Predictably Unequal? The Effects of Machine Learning on Credit Markets." *Journal of Finance* 77 (1): 5–47. https://doi.org/10.1111/jofi.13090.
  — Traditional and machine-learning default models and their distributional effects in mortgage lending. The AUC and
  calibration comparisons here are this repository's results. The valuation study's tract-level gaps are not
  borrower-level fairness measures.
- Glennon, Dennis, and Peter Nigro. 2005. "Measuring the Default Risk of Small Business Loans: A Survival Analysis Approach." *Journal of Money, Credit and Banking* 37 (5): 923–47. https://doi.org/10.1353/mcb.2005.0051.
  — A discrete-time hazard for the default of SBA 7(a) loans. The credit-loss model here is of the same kind, on
  later loans and with charge-off, an administrative event, as the outcome.
- Hand, David J. 2006. "Classifier Technology and the Illusion of Progress." *Statistical Science* 21 (1): 1–14. https://doi.org/10.1214/088342306000000060.
  — Argues that the measured advantage of sophisticated classifiers over simple ones overstates what survives in
  use, among other reasons because the population drifts. Here LightGBM ranked better than the logit and did not
  fix the level out of time; that is this repository's result.

## Prepayment

- Schwartz, Eduardo S., and Walter N. Torous. 1989. "Prepayment and the Valuation of Mortgage-Backed Securities." *Journal of Finance* 44 (2): 375–92. https://doi.org/10.1111/j.1540-6261.1989.tb05062.x.
  — A prepayment probability that depends on the economic state, estimated as an empirical prepayment function. This
  is the reduced-form benchmark the study follows.
- Stanton, Richard. 1995. "Rational Prepayment and the Valuation of Mortgage-Backed Securities." *Review of Financial Studies* 8 (3): 677–708. https://doi.org/10.1093/rfs/8.3.677.
  — Structural prepayment by borrowers who face heterogeneous transaction costs. That heterogeneity is not modelled
  here, so it is a candidate explanation for the new-lien shortfall.
- Deng, Yongheng, John M. Quigley, and Robert Van Order. 2000. "Mortgage Terminations, Heterogeneity and the Exercise of Mortgage Options." *Econometrica* 68 (2): 275–307. https://doi.org/10.1111/1468-0262.00110.
  — Default and prepayment as dependent competing risks with borrower heterogeneity. The prepayment study models
  competing exits too, but for proxy events (a sale and a new first lien). Its parameters are not comparable, and it
  does not show that missing heterogeneity causes the shortfall.
- Andersen, Steffen, John Y. Campbell, Kasper Meisner Nielsen, and Tarun Ramadorai. 2020. "Sources of Inaction in Household Finance: Evidence from the Danish Mortgage Market." *American Economic Review* 110 (10): 3184–3230. https://doi.org/10.1257/aer.20180865.
  — Danish households delay refinancing, and the delay differs across households. This is one candidate explanation
  for the new-lien shortfall, which began before the 2024 rate dip.
- Berger, David, Konstantin Milbradt, Fabrice Tourre, and Joseph Vavra. 2021. "Mortgage Prepayment and Path-Dependent Effects of Monetary Policy." *American Economic Review* 111 (9): 2829–78. https://doi.org/10.1257/aer.20181857.
  — The prepayment response to a rate cut depends on the incentives that the past rate path created. With few owners
  clearly in the money in the training months, the response to the September 2024 dip is hard to estimate. The
  measured incentive, the event definition and borrower differences remain competing explanations.
- Fonseca, Julia, and Lu Liu. 2024. "Mortgage Lock-In, Mobility, and Labor Reallocation." *Journal of Finance* 79 (6): 3729–72. https://doi.org/10.1111/jofi.13398.
  — Lock-in reduces moving. The paper estimates it from individual credit records and variation in the timing of
  origination, with borrowers' rates estimated from balance, term and payment. The proxy here assigns a market rate by
  purchase cohort, and its sale-side estimate is not identified.

## Valuation and disparity measurement

- Bailey, Martin J., Richard F. Muth, and Hugh O. Nourse. 1963. "A Regression Method for Real Estate Price Index Construction." *Journal of the American Statistical Association* 58 (304): 933–42. https://doi.org/10.1080/01621459.1963.10480679.
  — A price index from repeat sales of the same property, estimated by regression. This is the method of the self-built
  index; the smoothing, trimming and hold-out rules are this repository's.
- Avenancio-León, Carlos F., and Troup Howard. 2022. "The Assessment Gap: Racial Inequalities in Property Taxation." *Quarterly Journal of Economics* 137 (3): 1383–1434. https://doi.org/10.1093/qje/qjac009.
  — Racial gaps in property assessment relative to market values. The valuation study measures a related gap for
  vendor AVMs and shows that its size depends on how price tiers are defined (§9 of that report). That sensitivity is
  this repository's result, not a claim about the cited paper.
- International Association of Assessing Officers. 2013. *Standard on Ratio Studies*. Kansas City, MO: International Association of Assessing Officers. https://www.iaao.org/wp-content/uploads/Standard_on_Ratio_Studies.pdf.
  — The definitions of the coefficient of dispersion (COD) and the price-related differential (PRD) used for vendor
  values. The standard's thresholds are for property tax assessment, not for approving a bank AVM.

## Forecasting through shifts, simple benchmarks and forecast evaluation

- Clements, Michael P., and David F. Hendry. 1996. "Intercept Corrections and Structural Change." *Journal of Applied Econometrics* 11 (5): 475–94. https://doi.org/10.1002/(SICI)1099-1255(199609)11:5%3C475::AID-JAE409%3E3.0.CO;2-9.
  — Structural change as a source of forecast failure, and intercept corrections that reduce the bias after a
  shift at the cost of a larger forecast-error variance. Trailing recalibration in the credit-loss and prepayment
  studies is a correction of this kind.
- Castle, Jennifer L., Michael P. Clements, and David F. Hendry. 2015. "Robust Approaches to Forecasting." *International Journal of Forecasting* 31 (1): 99–112. https://doi.org/10.1016/j.ijforecast.2014.11.002.
  — Forecasting devices that stay close after unanticipated shifts in the level of a series. The comparison of such
  devices with the macro models in this repository is its own.
- Meese, Richard A., and Kenneth Rogoff. 1983. "Empirical Exchange Rate Models of the Seventies: Do They Fit Out of Sample?" *Journal of International Economics* 14 (1–2): 3–24. https://doi.org/10.1016/0022-1996(83)90017-X.
  — Structural exchange-rate models, given the realised values of their explanatory variables, forecast no better
  than a random walk. The back-tests here also give each model the realised macro path.
- Atkeson, Andrew, and Lee E. Ohanian. 2001. "Are Phillips Curves Useful for Forecasting Inflation?" *Federal Reserve Bank of Minneapolis Quarterly Review* 25 (1): 2–11. https://doi.org/10.21034/qr.2511.
  — Phillips-curve forecasts of inflation were no more accurate than a naive forecast from past inflation.
- Welch, Ivo, and Amit Goyal. 2008. "A Comprehensive Look at the Empirical Performance of Equity Premium Prediction." *Review of Financial Studies* 21 (4): 1455–1508. https://doi.org/10.1093/rfs/hhm014.
  — Most predictors of the equity premium did not beat the historical mean reliably out of sample.
- Makridakis, Spyros, Evangelos Spiliotis, and Vassilios Assimakopoulos. 2020. "The M4 Competition: 100,000 Time Series and 61 Forecasting Methods." *International Journal of Forecasting* 36 (1): 54–74. https://doi.org/10.1016/j.ijforecast.2019.04.014.
  — In a competition over 100,000 series, most of the most accurate entries were combinations of mainly statistical
  methods, and the pure machine-learning entries did poorly.
- Bates, J. M., and C. W. J. Granger. 1969. "The Combination of Forecasts." *Operational Research Quarterly* 20 (4): 451–68. https://doi.org/10.1057/jors.1969.103.
  — Combining two forecasts can give a lower error than either. The volume forecast here is an equal-weight mean of
  two.
- Stock, James H., and Mark W. Watson. 2004. "Combination Forecasts of Output Growth in a Seven-Country Data Set." *Journal of Forecasting* 23 (6): 405–30. https://doi.org/10.1002/for.928.
  — Simple combinations of many forecasts were more stable and more accurate than the individual forecasts and than
  more elaborate weighting schemes.
- Smith, Jeremy, and Kenneth F. Wallis. 2009. "A Simple Explanation of the Forecast Combination Puzzle." *Oxford Bulletin of Economics and Statistics* 71 (3): 331–55. https://doi.org/10.1111/j.1468-0084.2008.00541.x.
  — Estimation error in the weights explains why a simple average often beats estimated weights.
- Hyndman, Rob J., Anne B. Koehler, Ralph D. Snyder, and Simone Grose. 2002. "A State Space Framework for Automatic Forecasting Using Exponential Smoothing Methods." *International Journal of Forecasting* 18 (3): 439–54. https://doi.org/10.1016/S0169-2070(01)00110-8.
  — The state-space form of exponential smoothing with automatic model selection, the method behind the
  exponential-smoothing forecasts of the loan-book study.
- Wickramasuriya, Shanika L., George Athanasopoulos, and Rob J. Hyndman. 2019. "Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization." *Journal of the American Statistical Association* 114 (526): 804–19. https://doi.org/10.1080/01621459.2018.1448825.
  — The MinT reconciliation used to make the 40 volume series add up.
- Diebold, Francis X., and Roberto S. Mariano. 1995. "Comparing Predictive Accuracy." *Journal of Business & Economic Statistics* 13 (3): 253–63. https://doi.org/10.1080/07350015.1995.10524599.
  — The test of equal forecast accuracy used to compare volume methods and balance forecasts.
- Harvey, David, Stephen Leybourne, and Paul Newbold. 1997. "Testing the Equality of Prediction Mean Squared Errors." *International Journal of Forecasting* 13 (2): 281–91. https://doi.org/10.1016/S0169-2070(96)00719-4.
  — The small-sample correction applied to that test.
- Williams, W. H., and M. L. Goodman. 1971. "A Simple Method for the Construction of Empirical Confidence Limits for Economic Forecasts." *Journal of the American Statistical Association* 66 (336): 752–54. https://doi.org/10.1080/01621459.1971.10482340.
  — Limits for a forecast taken from the distribution of its past errors. The range attached to the balance
  forecast is built this way; that it held 8 of 16 later outcomes is this repository's result.
- Chatfield, Chris. 1993. "Calculating Interval Forecasts." *Journal of Business & Economic Statistics* 11 (2): 121–35. https://doi.org/10.1080/07350015.1993.10509938.
  — A review of interval forecasts, including the reasons they tend to be too narrow.
- Croushore, Dean, and Tom Stark. 2001. "A Real-Time Data Set for Macroeconomists." *Journal of Econometrics* 105 (1): 111–30. https://doi.org/10.1016/S0304-4076(01)00072-0.
  — Macro data as they stood at each date, as opposed to today's revised values. The back-tests here use revised
  values, a stated limit.

## Bank loss forecasting, stress tests and allowances

- Guerrieri, Luca, and Michelle Welch. 2012. "Can Macro Variables Used in Stress Testing Forecast the Performance of Banks?" Finance and Economics Discussion Series 2012-49. Washington, DC: Board of Governors of the Federal Reserve System. https://www.federalreserve.gov/pubs/feds/2012/201249/201249abs.html.
  — On public bank data, macro variables improve out-of-sample forecasts of some performance measures and not
  others, and the uncertainty around the forecasts makes alternative scenarios hard to tell apart. The comparison
  of model choice and scenario in the lifetime loss here is on loan-level SBA data and is this repository's.
- Covas, Francisco B., Ben Rump, and Egon Zakrajšek. 2014. "Stress-Testing US Bank Holding Companies: A Dynamic Panel Quantile Regression Approach." *International Journal of Forecasting* 30 (3): 691–713. https://doi.org/10.1016/j.ijforecast.2013.11.003.
  — A top-down model of bank losses and revenues on public data that forecasts their distribution.
- Hirtle, Beverly, Anna Kovner, James Vickery, and Meru Bhanot. 2016. "Assessing Financial Stability: The Capital and Loss Assessment under Stress Scenarios (CLASS) Model." *Journal of Banking & Finance* 69 (S1): S35–S55. https://doi.org/10.1016/j.jbankfin.2015.09.021.
  — A top-down stress-test model built on public regulatory data and simple econometric equations.
- Kapinos, Pavel, and Oscar A. Mitnik. 2016. "A Top-Down Approach to Stress-Testing Banks." *Journal of Financial Services Research* 49 (2–3): 229–64. https://doi.org/10.1007/s10693-015-0228-8.
  — A top-down stress test on public bank data. The SBA studies share its reliance on a short public history, but they build up from loan records and are not top-down in its sense.
- Chae, Sarah, Robert F. Sarama, Cindy M. Vojtech, and James Wang. 2018. "The Impact of the Current Expected Credit Loss Standard (CECL) on the Timing and Comparability of Reserves." Finance and Economics Discussion Series 2018-020. Washington, DC: Board of Governors of the Federal Reserve System. https://doi.org/10.17016/FEDS.2018.020.
  — For first-lien mortgages, the size and timing of CECL provisions depend on the assumed path of house prices,
  which makes provisions harder to compare across banks.

## From loans and regions to the aggregate

- Moulton, Brent R. 1990. "An Illustration of a Pitfall in Estimating the Effects of Aggregate Variables on Micro Units." *Review of Economics and Statistics* 72 (2): 334–38. https://doi.org/10.2307/2109724.
  — Standard errors of aggregate variables in micro data can be badly understated when the errors are correlated
  within groups. In the hazard models the macro terms vary only by month.
- Nakamura, Emi, and Jón Steinsson. 2018. "Identification in Macroeconomics." *Journal of Economic Perspectives* 32 (3): 59–86. https://doi.org/10.1257/jep.32.3.59.
  — Cross-sectional estimates identify relative effects; the aggregate effect is absorbed by time effects and needs
  further assumptions.
- Chodorow-Reich, Gabriel. 2020. "Regional Data in Macroeconomics: Some Advice for Practitioners." *Journal of Economic Dynamics and Control* 115: 103875. https://doi.org/10.1016/j.jedc.2020.103875.
  — How estimates from regional data relate to aggregate effects. The state panel of the loan-book study gave a
  response in sample that did not improve a forecast of the total; the reason is not identified here.
- Bachas, Natalie, Olivia S. Kim, and Constantine Yannelis. 2021. "Loan Guarantees and Credit Supply." *Journal of Financial Economics* 139 (3): 872–94. https://doi.org/10.1016/j.jfineco.2020.08.008.
  — Lenders bunch SBA loans at a size threshold in the guarantee schedule, so lending responds to the guarantee. The
  steps in loan size at the dates of programme changes here are a coincidence of dates; no test of cause was run.

## Estimation and inference methods

- Romano, Yaniv, Evan Patterson, and Emmanuel J. Candès. 2019. "Conformalized Quantile Regression." In *Advances in Neural Information Processing Systems 32*, 3520–30. Red Hook, NY: Curran Associates. https://proceedings.neurips.cc/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html.
  — Conformal calibration of quantile-regression intervals. Its coverage guarantee assumes the calibration and test
  data are exchangeable, so out of time and out of state only the measured coverage counts.
- Cameron, A. Colin, Jonah B. Gelbach, and Douglas L. Miller. 2011. "Robust Inference with Multiway Clustering." *Journal of Business & Economic Statistics* 29 (2): 238–49. https://doi.org/10.1198/jbes.2010.07136.
  — Cluster-robust inference with non-nested clustering. This is the county × month standard errors of the prepayment
  study.
- MacKinnon, James G., Morten Ørregaard Nielsen, and Matthew D. Webb. 2025. "Cluster-Robust Jackknife and Bootstrap Inference for Logistic Regression Models." *Econometric Reviews*, published online ahead of print. https://doi.org/10.1080/07474938.2025.2515161.
  — The cluster jackknife for logit, which the paper proposes because the standard cluster-robust variance can be
  unreliable. This is the leave-one-month-out check of the prepayment study.

## Research practice

- Lucas, Robert E., Jr. 1976. "Econometric Policy Evaluation: A Critique." *Carnegie-Rochester Conference Series on Public Policy* 1: 19–46. https://doi.org/10.1016/S0167-2231(76)80003-6.
  — Estimated relationships need not survive a change of policy regime. The 2020–21 payment relief shows the forecast
  risk when policy changes loan payments directly. The size of the relief overlay is a modelling judgement, not an
  estimate of how borrowers or lenders responded.
- Harvey, Campbell R. 2017. "Presidential Address: The Scientific Outlook in Financial Economics." *Journal of Finance* 72 (4): 1399–1440. https://doi.org/10.1111/jofi.12530.
  — Multiple testing, unreported tests and a call for transparent research practice. The plans hashed before fitting,
  the deviations log and the reporting of failed rules are this repository's way of doing that, not something the
  paper prescribes. The adaptive design across remediation rounds is the risk it warns about.

## Supervisory and accounting guidance

- Board of Governors of the Federal Reserve System and Office of the Comptroller of the Currency. 2011. "Supervisory Guidance on Model Risk Management." SR 11-7 / OCC Bulletin 2011-12, April 4. https://www.federalreserve.gov/boarddocs/srletters/2011/sr1107.pdf.
  — The structure of the validation reports: conceptual soundness, outcomes analysis, ongoing monitoring, use limits.
  It was replaced in April 2026 (next entry).
- Board of Governors of the Federal Reserve System, Office of the Comptroller of the Currency, and Federal Deposit Insurance Corporation. 2026. "Revised Guidance on Model Risk Management." SR 26-2 / OCC Bulletin 2026-13 / FDIC FIL-15-2026, April 17. https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm.
  — Supersedes SR 11-7. It sets no enforceable standards, is aimed mainly at banks with more than $30 billion in assets,
  narrows the definition of a model, and leaves generative and agentic AI out of scope. The reports here follow the 2011
  structure.
- Financial Accounting Standards Board. 2016. *Financial Instruments—Credit Losses (Topic 326): Measurement of Credit Losses on Financial Instruments*. Accounting Standards Update 2016-13. Norwalk, CT: Financial Accounting Standards Board. https://storage.fasb.org/ASU%202016-13.pdf.
  — The current expected credit loss (CECL) standard behind the lifetime-loss framing.
- Office of the Comptroller of the Currency, Board of Governors of the Federal Reserve System, Federal Deposit Insurance Corporation, and National Credit Union Administration. 2023. "Interagency Policy Statement on Allowances for Credit Losses (Revised April 2023)." *Federal Register* 88, no. 81 (April 27, 2023): 25479–88. https://www.federalregister.gov/documents/2023/04/27/2023-08876/interagency-policy-statement-on-allowances-for-credit-losses-revised-april-2023.
  — Beyond the reasonable and supportable forecast period, estimates revert to historical loss information or a proxy.
  The policy statement does not prescribe a four-quarter reversion; that choice, and reverting the macro inputs rather
  than the losses, are this study's assumptions.
- Board of Governors of the Federal Reserve System. 2026. *2026 Stress Test Scenarios*. Washington, DC: Board of Governors of the Federal Reserve System, February. https://www.federalreserve.gov/publications/2026-stress-test-scenarios.htm.
  — The baseline and severely adverse paths used in the lifetime-loss estimate. They are hypothetical scenarios, not
  forecasts.
