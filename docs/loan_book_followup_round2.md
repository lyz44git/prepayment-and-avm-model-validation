# Loan-book study: exploration, round 2 (candidates fixed 2026-12-02, before any was run)

Round 1 (docs/loan_book_followup_round1.md, loan_book_followup_record.md) left two items open: exit dollars of the book
and the charge-off dollars of young loans. It also left the balance table as a description, because its script was
not specified before the check. This file fixes round 2 before any of it is run. All fifteen December origins
(2009..2023) have now been seen and are the development set.

## Candidates

**Payoff hazard** (registered logit B plus):

| Code | Change | Reason |
|---|---|---|
| ER | approval-era effects, as M1v has for charge-offs | payoff behaviour differs by approval era |
| CR | 4-quarter log change of the commercial real estate price index (Fed scenario files), unlagged | a 7(a) loan is paid off when the business or its property is sold or refinanced |
| CRA | CR plus its interaction with log amount | large loans are the property-backed ones; in round 1 dollars were under-forecast in 2013-2019 while counts were not |
| RCh | B scaled by the square root of the trailing 12-month factor k of round 1 | RC over-corrected at turning points |
| CRAh | CRA scaled by the square root of its own trailing factor | both |

B, RC and the run rate R0 are carried for comparison.

**Charge-off hazard, young loans:** M1vi = M1v plus log amount x age-spline interactions (the charged-off young
loans are small; severity x gross approval overstates their dollars). Compared with M1 and M1v on the loans disbursed
in T+1..T+24: counts and dollars.

## Choice and check

- **Development:** the fifteen December origins. Payoff choice: lowest mean absolute log error of 24-month exit
  dollars (registered measure, charge-off hazard M1, realised macro). If the lowest candidate is not below B by more
  than 0.02, B is kept.
- **Check:** June origins 2010..2023 (fourteen), used in no run so far for runoff or for the balance; the volume
  forecasts at these origins exist (they are among the 57 quarter-ends) and their 12-month totals were scored, their
  24-month totals were not. The windows overlap the December windows.
- **At the check origins, run once:**
  1. exit dollars and remaining balance of the book: B, the chosen payoff candidate, RC, R0;
  2. 24-month US new-loan dollars: V2a (registered), E1, S1, C1;
  3. balance at T+24: (B, V2a) registered; (B, E1); (B, S1); (B, C1); (chosen payoff, C1). Bands as registered:
     exits 0.85-1.15, volume 0.75-1.25, balance 0.90-1.10. The registered share of origins was 6 of 8; for fourteen
     origins that is 11.
  4. charge-offs of the loans disbursed in T+1..T+24: M1, M1v, M1vi.
- Everything at the check origins is reported, whichever way it falls.
