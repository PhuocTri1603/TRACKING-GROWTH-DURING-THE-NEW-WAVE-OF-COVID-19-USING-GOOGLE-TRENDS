# Initial reproducibility audit (code inspection only)

Date: 2026-12-10. Source: original `main` branch. **No model training, metric reproduction or data integrity test has been run yet.** Entries below are file- and script-level observations only.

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

Current reproduction status: **Pending**. Do not interpret this as failure of the historical scientific findings.

## Immediate next checks
- Read file headers, frequency distribution, country counts and date ranges.
- Identify the intended growth target in the thesis.
- Compare original predictions and saved result files.
- Confirm benchmark's training/test chronology.
- Document results with versioned input hashes and explicit tolerances before publishing claims.
