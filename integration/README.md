# AV-Guard · Integration review

Run from the repository root. Keep private inputs and outputs outside Git.

    python -m unittest integration.test_review -v
    python -m integration.prepare AVGuard_AV54.zip manifest_v5_review_only.csv outputs/review1

Use a fresh destination for each run. This review targets the 52 non-pilot clips in the v5 split. The script checks known group fields and the corrected pairs, validates the AV grid and writes fold_N/av, coverage.csv, baselines/B1.csv, baselines/B2.csv and scores/av_cost.csv. Unknown donors may still overlap. Do not infer audio labels from visual labels. The split is provisional. Repeat preparation if assignments change.

## After independent predictions arrive

Use the same manifest for all branches. Verify each model used only other folds for training and any calibration. Do not import masks or method labels as predictors. Put held-out contract CSVs under outputs/review1/fold_N/audio and outputs/review1/fold_N/eyes. Raw eye features require a scoring model first. Files alone do not prove correct training or calibration.

    python -m integration.compare outputs/review1 manifest_v5_review_only.csv

The exploratory fusion_review.csv contains quality-weighted, equal-weighted and three leave-one-branch-out variants. The root fusion.py selects the strongest interval using ten consecutive half-second steps, requiring eight usable windows. Unavailable scores remain empty. A branch with zero usable windows across the entire run stops processing. Report per-branch coverage and compare variants on the same clips. Raw AV Cost is uncalibrated. Fused scores are not probabilities. B1 and B2 remain separate baselines. No thresholds, AUC, B3 model or final evaluation are fitted here.
