# FilingSignal

**Does unusual change in 10-K / 10-Q language flag mispricing and financial distress before the ratios move?**

Type in a ticker and the dashboard:

1. downloads the company's last 10 years of 10-K and 10-Q filings from SEC EDGAR (free, official),
2. compares each filing's **Risk Factors** and **MD&A** with the matching filing one year earlier
   (10-K vs prior 10-K; 10-Q vs the *same quarter* last year),
3. finds the exact **new sentences** and tags them by risk theme (liquidity, debt/covenants, going concern, ...),
4. picks **comparable companies** (same SEC industry code, closest in size) and analyzes their filings too,
5. scores how unusual the change is (**Filing Change Score**, 0–100) against a research universe of ~150 companies,
6. reports what that historically meant: **expected next-quarter excess return vs. the sector** ("over/underpriced")
   and **12-month distress-onset probability**, next to the out-of-sample track record of those estimates.

Everything shown links back to the source filing on sec.gov. All data sources are free.
