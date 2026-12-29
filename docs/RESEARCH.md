# Research review and experiment priorities

[Measured results](../README.md#measured-results) · [Implementation](ARCHITECTURE.md) · [Code audit](REVIEW.md)

The strongest finding from this repository is that model complexity did not buy better screening performance on the new holdout. The generator also illustrates why apparently excellent novelty and diversity can coexist with weak distribution matching. The papers below informed decisions and follow-up experiments. Their published metrics use different populations and protocols.

## A. Define the endpoint before comparing architectures

[Wu et al., MoleculeNet](https://doi.org/10.1039/C7SC02664A) standardized molecular benchmarks. The [DeepChem HIV loader](https://deepchem.readthedocs.io/en/stable/api_reference/moleculenet.html#deepchem.molnet.load_hiv) explains the CA/CM merge. The positive class pools two levels of historical screening activity. A positive prediction cannot identify the responsible target, establish potency or justify a treatment decision. The 1,039 CM rows account for about 72% of the 1,443 positives. A model could perform differently on the smaller CA subset.

[Fourches, Muratov and Tropsha](https://doi.org/10.1021/ci100176x) explain why chemical identity and structure curation matter for quantitative structure–activity models. Here the largest unresolved issue is entity definition. The conservative input contract removes 308 positive records, including 255 multi-component rows. Measure the impact of an independently reviewed parent mapping before discarding or automatically merging those records. Where several source rows collapse to the same parent, freeze the grouping before splitting and report conflicting labels separately. Also report CA and CM recall separately in a future protocol.

The [OGB graph benchmark](https://ogb.stanford.edu/docs/graphprop/) specifies 41,127 graphs, scaffold splitting and ROC AUC for ogbg-molhiv. The released run uses 37,134 curated rows and four local splits. A credible leaderboard comparison would require a separate run using the official identities, split indices, evaluation code and reporting rules. There is no defensible conversion from this run's AP or ROC AUC to an OGB rank.

## B. Measure generalization, including where the split can fail

[Yang et al.](https://doi.org/10.1021/acs.jcim.9b00237) examined scaffold and chronological splits and directed message passing. Their results support a scaffold control when timestamps are unavailable. They also report variation across datasets. A scaffold split cannot establish prospective performance. Different cores can have very similar functional groups while small structural changes can flip activity.

[Scaffold Splits Overestimate Virtual Screening Performance](https://arxiv.org/abs/2406.00873) compares alternative splits across 60 cancer cell line datasets. That result motivates stress testing here, without transferring its effect size to HIV. [DataSAIL](https://doi.org/10.1038/s41467-025-58606-8) treats information leakage as a similarity-aware allocation problem. A useful next comparison is a predefined similarity-cluster split alongside the current scaffold split. Report nearest-training similarity distributions, positive counts, AP, coverage, and error by similarity band for both splits. Use the entire training pool for that audit, since the web app uses only 2,048 references for interactive speed.

The new evaluation uses a paired bootstrap by scaffold. It respects correlation within the chosen groups. It does not estimate uncertainty under retraining or changes to the source population. Repeat the complete protocol across predeclared seeds, publish every run and reserve independently sourced data for confirmation. Never keep the split with the best outcome.

## C. Compare representations on equal footing

[Gilmer et al.](https://proceedings.mlr.press/v70/gilmer17a.html) separate neighborhood message passing from graph readout. This makes the ablations actionable. Feeding a bond tensor to the forward signature has no effect unless messages consume it. In the revised network every message uses the bond projection. The pooling strategy allows all atoms to influence the result. The graph experiments do not establish that this particular pooling choice causes the observed performance difference.

The [correction to Yang et al.](https://doi.org/10.1021/acs.jcim.9b01076) is especially relevant. Corrected Morgan random forest results substantially changed the comparison on HIV. A weak or incorrectly implemented baseline can make a GNN look unusually good. This project therefore gives the fingerprint model its own validation search and permits it to win. The baseline here is logistic regression, a different estimator from that paper.

[Heid et al., Chemprop](https://doi.org/10.1021/acs.jcim.3c01250) describe messages on directed bonds that exclude immediate reverse traversal. Our network uses directed edge lists but maintains hidden states on atoms. This distinction matters for reproduction. The next comparison should include a Morgan tree ensemble, Chemprop D-MPNN and an ablation of the current graph network without bond features, using the same split files, comparable search budgets, fixed seed list and identical calibration protocol. A stacked predictor would need out-of-fold scores within training. Preserve the final holdout for reporting.

## D. Separate ranking, decisions and calibration

[Saito and Rehmsmeier](https://doi.org/10.1371/journal.pone.0118432) explain the relevance of precision–recall curves under class imbalance. The held-out positive rate is 2.74%. Always predicting negative achieves 97.26% accuracy and finds zero positives. The primary model has 97.21% accuracy before abstention yet identifies 30 positives. Plain accuracy would favor the useless policy. Report stepwise average precision separately from trapezoidal PR area, ROC AUC and precision and recall at the frozen cutoff.

[Guo et al.](https://proceedings.mlr.press/v70/guo17a.html) and [Vaicenavicius et al.](https://proceedings.mlr.press/v89/vaicenavicius19a.html) motivate calibration and its separate evaluation. Positive weighting changes the effective class prior. Our two-parameter sigmoid can learn an intercept as well as a slope. Brier score and ten equal-count bins are in the report. In the highest Morgan bin, average score was 15.34% and observed prevalence 13.96%. This is one bin of 394 observations. No individual probability guarantee follows.

The selected F1 cutoff is a default. If missing positives is costly, define a recall floor or a review budget before any further evaluation. Compare validation recall at a fixed screened fraction, precision at that fraction, false negatives and abstention rate together. A lower cutoff trades more false positives for fewer missed positives. Changing it on the current test labels would repeat the original error.

## E. Evaluate generation as a distribution

[Segler et al.](https://doi.org/10.1021/acscentsci.7b00512) demonstrate molecular sequence learning with recurrent networks. [Krenn et al.](https://doi.org/10.1088/2632-2153/aba947) introduce SELFIES. A robust syntax does not imply that an output is relevant, novel, safe, synthesizable or even accepted by a stricter application parser. We chose a small unconditional GRU to keep sampling reproducible on CPU and to make failure modes measurable.

[GuacaMol](https://doi.org/10.1021/acs.jcim.8b00839) separates distribution learning from objective-driven design. [MOSES](https://doi.org/10.3389/fphar.2020.565644) evaluates sets using complementary metrics. Our report borrows the ideas of uniqueness, training overlap and internal diversity. It uses its own curated population and filters. Official benchmark results would require separate runs. In particular, the 97.3% acceptance figure folds decoding, sanitation and project eligibility together.

| Diagnostic | Generated | Eligible training sample | Interpretation |
|---|---:|---:|---|
| Distinct structures compared | 498 | 498 | Equal sample sizes, one seed |
| Different scaffold keys | 340 | 389 | Lower scaffold coverage despite high fingerprint diversity |
| Mean pairwise fingerprint distance | 0.9185 | 0.9037 | Distance alone would favor the generator |
| No ring | 18.7% | 6.2% | About three times as common |
| Largest ring over eight atoms | 21.1% | 1.8% | About twelve times as common |
| Median mass in Da | 244.3 | 313.8 | Samples skew smaller |
| Median number of rings | 1 | 3 | Different topology distribution |

[Raw diagnostics](generation.json) include one-dimensional Wasserstein distances in native descriptor units. Large-ring and acyclic fractions can both be elevated when ordinary ring systems are underrepresented. Check this across seeds and a held-out structural reference. Do not simply filter away the mismatch and report acceptance only on survivors.

[Renz et al.](https://doi.org/10.1016/j.ddtec.2020.09.003) analyze failure modes of molecular optimization. A [retrospective validation study](https://doi.org/10.1186/s13321-023-00781-1) explains why comparison to existing libraries cannot settle whether new molecules are useful. Rewarding the generator with this classifier and then reporting that classifier's scores would be circular. Keep the sampler independent, include a resampling baseline and compare structural distributions before considering any downstream interpretation.

## F. What to test next

| Order | Experiment | Decision rule |
|---|---|---|
| 1 | Review multi-component records and grouped parent identities. Repeat on the common supported population and report recovered coverage separately. | Change curation only if entity identity is defensible and the effects on rare labels and overlap are documented. |
| 2 | Predeclare validation operating costs, seeds and a second split based on similarity. Compare tree ensembles and Chemprop with both current models. | Promote only a reproducible improvement at the chosen operating constraint with acceptable calibration and latency. |
| 3 | Compare the GRU to a [junction-tree VAE](https://proceedings.mlr.press/v80/jin18a.html) that assembles recurring substructures. Use the same structural corpus and generation budget. | Require narrower gaps in ring size, mass and scaffold diversity without collapsing to training copies. |
| 4 | If motif vocabulary limits generalization, evaluate [DiGress](https://openreview.net/pdf?id=UaAD-Nu86WX) as a categorical graph diffusion model. | Justify additional sampling cost with structural gains on held-out references across seeds. |
| 5 | Seek an independent, legally reusable, endpoint-matched labeled cohort. Freeze identity mapping, model and threshold before accessing outcomes. | Keep public claims retrospective until an external evaluation supports broader use. |

No alternative model in this roadmap is claimed to have been trained in the current release.
