# Reproducibility audit — original ANN and historical results

Date: 2026-12-10. Source: original `main` branch, examined from the audit branch. Initial observations below are retained as historical notes; execution results and remaining limitations are recorded in the final section.

## Observed original artifacts
- `README.md`: 22 economies; Google Trends weekly GDP-growth tracker, ANN and SHAP.
- `ANN and SHAP tool`: MLPRegressor(300,10), adam, five-member ensemble; quarterly/monthly/weekly tracking and KernelExplainer.
- `Test performance`: AR(4) benchmark and RMSE comparisons.
- `The case of Vietnam`, `Visualization`: country and aggregate visualizations.
- `train1.csv`, `qquarterly.csv`, `qmonthly.csv`, `qweekly.csv`: tracked root-level data.
- `Result/`: saved tracker and SHAP CSV files, RMSE Excel.
- `Full_Text.docx`, `Thesis.pdf`: archived manuscripts.

## Issues requiring verification
1. Original scripts set `os.chdir("D:\\Study\\VNP")` and expect a `DataThesis3` directory not present at the same path in the repository.
2. `ANN and SHAP tool` constructs an 80/20 random split but calls `mlp.fit(X, y)` on the entire data, not on `X_train, y_train`. Thus that split is not an out-of-sample test.
3. A random observation-level split would not support a strict time-ordered forecasting evaluation by itself.
4. `Test performance` refers to `DataThesis3/qtracker.csv` although the tracked result file is `Result/qtracker1.csv`; compatibility and contents are unverified.
5. The Vietnam script references `VietnamCovid.xlsx`; no such file was seen in the initial root or listed data/results directories.
6. The scripts are not packaged as a portable Python project with an explicit lockfile/CI pipeline.
7. Some preprocessing is applied to entire input datasets before fitting; verify availability and leakage at every forecast origin.
8. Comparison to AR(4) needs careful evaluation of publication windows, fitting samples and prediction alignment.
9. SHAP scores do not establish causality, and their stability requires checking under resampling and across years.

## Audit criteria
- **Verified**: supported by inspecting original source text or GitHub inventory.
- **Pending**: requires actual data checks, execution or a research choice.
- **Blocked**: historical input unavailable or technically unrecoverable.

Current reproduction status: **Partial pass** for original quarterly and weekly trackers; monthly tracker unresolved; historical RMSE-table equivalence not established. Do not interpret this as a verdict on scientific forecasting validity.

## Immediate next checks
- Read file headers, frequency distribution, country counts and date ranges.
- Identify the intended growth target in the thesis.
- Compare original predictions and saved result files.
- Confirm benchmark's training/test chronology.
- Document results with versioned input hashes and explicit tolerances before publishing claims.

## Verified execution — GitHub Actions run 48508663797 (2026-12-10)

[Run](https://github.com/PhuocTri1603/TRACKING-GROWTH-DURING-THE-NEW-WAVE-OF-COVID-19-USING-GOOGLE-TRENDS/actions/runs/48508663797); original data and MLP specifications unchanged; 5 ensemble members fitted with seeds 0,1000,2000,3000,4000, early-stop iterations 38,50,36,45,47. Python 3.9.25; scikit-learn 1.0.2. Artifact ID 16384873153, ZIP digest `sha256:1a5314574a7415018acaabe7d9e248482af1788c583228492fca6f21becf245b`.

Matched archive versus re-run prediction:

| Frequency | Matched observations | Difference RMSE | Difference MAE | Correlation | Absolute discrepancy <= 1e-6 |
|---|---:|---:|---:|---:|---:|
| Q | 1496 | 1.07e-15 | 6.07e-16 | ~1.0 | 1496 |
| M | 4466 | 1.234352545 | 0.819204229 | 0.979251 | 0 |
| W | 4598 | 1.55e-9 | 8.73e-10 | ~1.0 | 4598 |

All three sets have unique country/date keys; 22 economies. Original training file has 1403 rows, no missing cells; quarterly, monthly, weekly input files have 88,264,1144 rows respectively with missing fields which are omitted by the original preprocessing.

### Monthly discrepancy diagnosis

Every country has 203 matched monthly observations. Largest country-level difference RMSE: AZ 1.856863, MN 1.844977, AM 1.815519, GE 1.721134, BN 1.577394. Lowest: TH 0.476131. VN 0.993599. Largest individual difference: AZ 2006-07, predicted 33.282935 versus archive 19.417146, absolute error 13.865788.

Monthly difference RMSE: 2005 1.642608, 2006 1.975360, 2014 0.680033, 2018 0.643253, 2020 1.205670, 2021 2.249126. The difference exists in every year. Same-month alignment RMSE 1.23435, whereas +/-1 month is about 5.53–5.54 and +/-3 months about 5.61–5.67. Affine fit `archive ~ 1.00990974*rerun - 0.09178706` leaves residual RMSE 1.232707: neither simple timestamp shift nor constant affine rescaling explains it. Quarterly aggregation of monthly tracker does not equal the quarterly tracker (comparison RMSE 4.138; rerun 4.086); aggregation is **not an equivalence expectation** because the features and frequencies differ.

**Unresolved provenance:** `ANN and SHAP tool` computes `my_pred=history.predict(m)` but includes no export to `Result/mtracker.csv`; absence of saved exact export and historical data version prevents attribution of the differences to a specific step. Different input vintage/export handling is only a hypothesis, not a demonstrated cause. Do not adjust historical tracker to force a match.

### RMSE methodology versus archived workbook and presentation

Original `Test performance`: `Unadjusted=RMSE(growth, tracker)`, `Standardised=Unadjusted/np.std(growth)`, `Relative to AR(4)=Unadjusted/RMSE(growth, AutoReg(4) fitted on full country series)`. It reads an untracked `DataThesis3/qtracker.csv` containing growth and tracker. The currently available `Result/qtracker1.csv` contains no growth column. Diagnostics in the artifact merge archived tracker with `train1.csv`, which **is not the same documented input** and has its own coverage.

Crucial sample mismatch: `train1.csv` stops at **2021 Q1**; original manuscript results refer to the period through **2021 Q3**. With AR(4) first four observations omitted, most countries have only 61 quarterly observations for the full sample and five for 2020Q1–2021Q1, versus seven quarters for 2020Q1–2021Q3. VN has just 42 valid full-period observations and only one valid 2008Q4–2010Q4 observation; standardised RMSE for that VN crisis row is undefined (the current diagnostic emits infinity). Treat this as an **audit script reporting defect**, not a substantive result.

Example original workbook `Result/RSMEs.xlsx` COVID-19-period Unadjusted RMSE versus provisional rerun using incomplete `train1.csv` coverage: China 2.276 vs 3.906, Japan 0.808 vs 0.923, Korea 0.499 vs 0.441, Thailand 1.183 vs 2.187, Viet Nam 1.186 vs 1.243. The values **cannot be treated as strict reproducibility failures** until the exact GDP series, forecast-alignment and coverage have been restored.

The file named `Thesis.pdf` is formatted as presentation slides with a results table, not a full detailed manuscript. Its table for 2005–2021, 2008–2011 and 2020–2021 is directionally aligned with the archived workbook latest worksheet, but the diagnostic sample is not identical. The repository also contains `Full_Text.docx`, which needs separate detailed cross-check if methods or tables differ.

Original `train_test_split` does not affect fitting because `mlp.fit(X,y)` trains on the full sample. The historical AR(4) benchmark also fits the full country series before predictions. The reproduced historical RMSE is therefore **in-sample model fit** (not independently validated real-time forecasting accuracy).

### Scientific status and next acceptance gates

1. **Accepted:** computational reproducibility of saved quarterly/weekly ANN predictions under archived inputs and model parameters.
2. **Pending:** audit provenance of `mtracker.csv` using historical export code/version or reconstruct input transformations; do not create a fictitious explanation.
3. **Pending:** exact paper/workbook RMSE table recreation from the original GDP and tracker merged file (or audited reconstruction), matching sample windows per country.
4. **Pending:** change diagnostic reporting to show undefined standardized RMSE for groups with fewer than two observations rather than infinity.
5. **Not attempted:** out-of-sample/real-time redesign, new features, data extension or new models; outside Sprint 1.
