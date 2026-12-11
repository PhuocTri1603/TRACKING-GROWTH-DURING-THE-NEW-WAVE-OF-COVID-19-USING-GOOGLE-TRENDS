# Research revival roadmap — Google Trends economic nowcasting

Status: proposed research roadmap, not an approved redesign. Baseline branch: `main`. Research branch: `research/nowcasting-revival-audit`.

## Principle
Preserve the 2021 thesis, scripts, datasets, and results on `main`. Do not overwrite original source files. Record evidence separately from hypotheses and proposed enhancements. Reproduce results first; expand the research only after an explicit methodological review.

## Phase 1 — Reproducibility audit (current)
1. Inventory every tracked input, result and reference in original scripts.
2. Construct a mapping from legacy `DataThesis3/...` references to tracked repository paths; flag missing assets.
3. Validate data schema (dates, country coverage, frequencies, feature dimensions, missingness) and the original sample window.
4. Reconstruct historical execution environment and run the original logic in a sandbox, documenting deviations without silently repairing them.
5. Recompute legacy tracker and score tables where source data permit; compare to the archived outputs with pre-specified numerical tolerances.
6. Produce an audit report with a pass/fail/blocked status for each result. Do not claim reproduction before executing tests.

## Phase 2 — Forecast validation
- Define the target, observation timestamp, release lag, and prediction horizon precisely.
- Use expanding/rolling-origin splits rather than random train/test splitting.
- Fit every preprocessing operation only on the training window.
- Compare a simple historical mean or naive benchmark, AR(4), regularized linear model, and ANN.
- Report MAE, RMSE, bias, and uncertainty of differences using appropriate dependence-aware methods.
- Investigate look-ahead bias, overlapping horizons, model selection and country clustering.

## Phase 3 — New research
- Extend the series to post-pandemic years where licensing and data availability permit.
- Preserve download timestamp, query specifications, geography, category, time window, scaling method, sampling repetitions, and versioned data snapshots for Google Trends.
- If historical data vintages are unavailable, call the backtest *pseudo-real-time* rather than true real-time.
- Test incremental predictive value of Google Trends against publication-lag-aware official indicators.
- Study heterogeneity across countries and periods without assuming causal attribution from SHAP.

## Proposed research questions (awaiting approval)
1. Incremental real-time information in search data.
2. Forecasting gains in tranquil versus stressed regimes.
3. Stability of the most informative search topics.
4. Pooled versus country-specific forecasting.

## Deliverables
- `docs/research/reproducibility-audit.md` (living audit)
- Frozen baseline and explicit input manifest
- Environment lock / executable scripts, without modifying archived files
- Reproducible forecast comparison and model documentation
- Research results, then manuscript and dashboard (only after validation)
