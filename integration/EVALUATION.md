# AV-Guard · Preliminary evaluation

Run from the project root with the integration branch and modules/audio/requirements.txt installed. Use a fresh output folder each time.

    python -m unittest integration.test_evaluate integration.test_review -v
    python -m integration.evaluate outputs/review1 manifest_v5_review_only.csv outputs/eval_av_v1

The reference outputs use the 52 provisional v5 clips. The target visual_fake indicates video editing. Audio synthesis and donor identity are unverified. The pilot is excluded. Verify that the same manifest was used for preparation, training and evaluation.

B1, negative SyncNet confidence and event-weighted AV Cost are fixed scores. For each held-out fold choose the threshold with highest positive-class F1 on the other four folds. Break ties with the largest threshold. Predict edited at score >= threshold. ROC-AUC uses continuous scores. These results are exploratory because the dataset was already inspected. F1 rewards high recall and ignores true negatives. On 26 positives and 26 negatives, always predicting edited gives F1 0.667 and 26 false alarms.

Use --b3 for baselines/B3.csv and --fusion for fusion_review.csv only when actual held-out predictions are ready. Each learned method must exclude the outer test fold from training, calibration and threshold selection. Provide --thresholds with columns method,fold,threshold from independent inner validation for these methods. Without these thresholds only ranking and coverage are reported for them. Never train thresholds on pooled out-of-fold predictions from other folds that used the target fold in their own training. Verify provenance separately. Check comparability of learned score scales across folds.

metrics.csv reports available cases per method and the common intersection. Blank values are undefined. Coverage is scored clips divided by all 52 clips. Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). Rows of each confusion matrix are actual classes and columns are predictions. Only the common set is plotted. Decisions, private scores and figures remain outside Git.
