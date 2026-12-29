# Repository audit and corrective actions

[Audited revision ca19da3](https://github.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction/tree/ca19da3f9314e4f3dbfb94af145dd4897b80e4c5) · [New architecture](ARCHITECTURE.md) · [Research review](RESEARCH.md)

The largest defect was the experimental design. The test labels affected training, tuning and checkpoint selection. That invalidates a claim of independent test performance even though there were no exact train/test duplicates. The repository also lacked a deployable checkpoint. Adding a generator to that workflow would have amplified uncertainty in its scores.

## What was reviewed

The tree contained 75,665 tracked files. I read the source modules, all three models, application, configuration, dependencies and documentation. I checked all four CSVs and inspected the four saved confusion matrices. I inventoried the 75,635 tracked processed files and bytecode without loading serialized objects. The visualization SDF and PNG are ancillary assets outside the training path. The review does not attest to each legacy binary's contents.

## Findings ordered by impact

Links refer to the original files. The replacement modules are in this branch.

| Priority | Evidence and consequence | Resolution |
|---|---|---|
| Critical | [main.py](https://github.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction/blob/ca19da3/main.py#L151-L188) feeds test F1 into the scheduler, early stopping and checkpoint selection. [train_optimization.py](https://github.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction/blob/ca19da3/train_optimization.py#L104-L186) tunes on test labels and reuses them to select the final epoch. | One training module reads train, validation and calibration only. [Release](../pipeline/release.py) verifies frozen selections and evaluates both locked models. |
| Critical | [app.py](https://github.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction/blob/ca19da3/app.py#L146-L175) uses unrestricted checkpoint loading and accepts a server path from the UI at lines 274–276. A path check can succeed for an incompatible model. Catch-all failures become “no model.” | No user-supplied path or pickle in the deployed service. Six fixed files are hashed, NPZ loading disallows Python objects, and startup exercises both model paths. Missing or corrupt releases fail closed. Hashes alone cannot authenticate an attacker-controlled release. |
| High | [dataset_featurizer.py](https://github.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction/blob/ca19da3/dataset_featurizer.py#L25-L55) skips invalid structures but still counts every row and lists its expected file. Changed CSVs can reuse stale caches keyed by filename and index. | One parser, recorded rejection reasons, immutable partition files and content checks. No per-row disk cache. |
| High | [main.py](https://github.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction/blob/ca19da3/main.py#L207-L225) creates a fresh optimizer per trial while reusing the same trained model. Trial order changes results. The independent Optuna entry point creates fresh models but still uses the test set. | Independent fits for each regularization setting and each architecture. One validation metric drives selection. |
| High | [train.py](https://github.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction/blob/ca19da3/train.py#L165-L227) transposes the confusion matrix inputs, computes ROC AUC from binary calls, stops on test loss and saves the final weights. [main.py](https://github.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction/blob/ca19da3/main.py#L191-L205) can evaluate random weights when a checkpoint is missing. | Threshold-independent metrics use continuous scores. Rows are truth, columns prediction. The best validation state is restored. No random fallback. |
| High | [inference.py](https://github.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction/blob/ca19da3/inference.py#L18-L68) discards the parent path, assumes labels and a default hidden width, and squeezes away the final singleton dimension. The UI duplicates features. | Input files are honored, unlabeled inference is supported, feature code is shared, model dimensions travel with the release, singleton batches are tested. |
| High | [app.py](https://github.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction/blob/ca19da3/app.py#L342-L366) calls the weighted-loss sigmoid “confidence” for either label. A value near zero actually refers to the positive class and weighting changes the operating point. | Fit separate sigmoid calibrators on held-out calibration rows. Use validation for F1 cutoffs. Report scores, thresholds, abstentions and exact training matches. |
| Medium | GNN1 and GNN2 ignore bond attributes. GNN3 uses them only in GAT blocks. TransformerConv operates on supplied edges. Calling it global attention is inaccurate. Repeated TopK stages retain roughly 12% of nodes in the final block before rounding, although the readout also includes earlier blocks. | Preserve [original models](../model) for ablations. The new network uses bonds at every step and pools all atoms. Compare with fingerprints before choosing a primary model. |
| Medium | [oversample_data.py](https://github.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction/blob/ca19da3/oversample_data.py) replicates positives and shuffles without a fixed seed. The saved oversampled CSV has 71,634 rows including 34,506 repeated strings. The default training path used the original split. | No replicated data in the new run. Learn class weights only from training. |
| Medium | Multiple entry points disagreed on paths, hyperparameters and checkpoint formats. The old requirements included unused dependencies and compiled extension pins. The UI's dataset view preferred the train CSV, making counts look like whole-corpus figures. | Separate serving dependencies from training. One CLI orchestrates a run. The benchmark reads its report from the released artifacts. |

## Data reconciliation

| File or claim | Rows | Positive | Negative |
|---|---:|---:|---:|
| Old README, overall | 41,127 | 1,512 | 39,615 |
| Actual raw CSV | 41,127 | 1,443 | 39,684 |
| Old train CSV | 37,128 | 1,278 | 35,850 |
| Old test CSV | 3,999 | 165 | 3,834 |
| Old replicated train CSV | 71,634 | 35,784 | 35,850 |
| New curated population | 37,134 | 1,135 | 35,999 |

The raw file has 404 CA rows, 1,039 CM rows and 39,684 CI rows. Every binary label matches this mapping. The old README also listed 32,901 training and 8,238 test rows. Those add to 41,139 and describe neither CSV.

With RDKit 2026.09.3, five old training strings and two old test strings failed parsing. Among parsed rows, train/test overlap was zero for canonical isomeric SMILES and 592 for non-chiral Murcko scaffold keys, including the shared acyclic bucket. 2,154 of 3,999 test records had a scaffold seen in training. This changes the generalization question. It does not prove duplicate leakage. Reproduce with `python -m pipeline.audit_legacy` and compare [legacy.json](legacy.json).

GNN1 and GNN3 have identical plot hashes and both show 48 true negatives, zero predicted positives and two missed positives. GNN2 shows 7 TN, 41 FP, 1 FN and 1 TP. The root plot shows 13 TN, 35 FP, 0 FN and 2 TP. Each totals 50. The quick-test code also selects 50 rows, but the plots have no run manifest proving how they were produced. Original weights were absent.

## What the filter costs

| First rejection | Rows | Positive |
|---|---:|---:|
| Multiple components | 3,086 | 255 |
| Unsupported element | 806 | 37 |
| Heavy atom or bond count | 91 | 16 |
| Single-component parse failure | 6 | 0 |
| Unsupported atom state | 3 | 0 |
| Length | 1 | 0 |
| **Total** | **3,993** | **308** |

One of the seven raw parse failures is rejected earlier as multi-component. There were no duplicate or conflicting canonical keys among the surviving rows. The filter removes 9.7% of rows but 21.3% of positives. The trained model therefore addresses a narrower chemical population. Removing counterions blindly could change the recorded entity. A separate curated parent-structure study is the first data experiment to run.

## Re-evaluation of the original models

The [validation ablation](ablation.json) used the same curated folds, current atom and bond features, width 32, seed 42, five epochs, weighted training and no test labels. Best validation AP was 0.1025, 0.1581 and 0.1998 for GNN1, GNN2 and GNN3 respectively. This short study measures their behavior under the new harness. Different training budgets and changed features preclude interpreting it as a full reproduction or a definitive ranking. See [the measured release](../README.md#measured-results) for the separate, locked comparison.
