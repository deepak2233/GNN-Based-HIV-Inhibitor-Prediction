<h1 align="center"><img src="web/public/mark.svg" width="34" height="34" alt="" align="absmiddle"> MolGraph</h1>

<p align="center">
  <strong>HIV screening research with molecular fingerprints and graph neural networks</strong><br>
  Compare predictions, inspect molecular structures and explore a separate SELFIES generator.
</p>

<p align="center">
  <a href="https://molgraph-screen.vercel.app/"><strong>Open the web app</strong></a> &nbsp;·&nbsp;
  <a href="#test-cases">Try the test cases</a> &nbsp;·&nbsp;
  <a href="#measured-results">See results</a> &nbsp;·&nbsp;
  <a href="#run-locally">Run locally</a> &nbsp;·&nbsp;
  <a href="docs/ARCHITECTURE.md">Architecture</a>
</p>

[![MolGraph showing caffeine in 3D alongside the Morgan and graph model scores, decision thresholds and molecular properties](docs/screenshots/predict.png)](https://molgraph-screen.vercel.app/#predict)

**Does a graph neural network beat a fingerprint model on unseen molecular scaffolds?** On this split, Morgan fingerprints with logistic regression reached **0.298 average precision** on the held-out test set. The bond-aware GNN reached **0.136**. The app shows both scores and explains when it withholds a decision.

> [!IMPORTANT]
> **Research use only.** MolGraph estimates a historical DTP HIV screen label. The primary model missed 78 of 108 positives at its fixed threshold. Scores cannot establish activity in a new experiment, clinical benefit or safety. Use only public, non-confidential inputs on the hosted app.

## Explore the workspace

Open [Predict](https://molgraph-screen.vercel.app/#predict). Enter a SMILES string and select **Predict HIV inhibition**, or choose **Caffeine** as a working example. The verdict above the visualization states **Predicted HIV inhibitor**, **Predicted non-inhibitor**, or a **Tentative** prediction outside reference coverage. Drag the molecule to rotate the computed conformer, switch to **2D** to inspect bonds, and compare the model scores and thresholds. Valid unseen inputs receive estimates from both frozen trained models. Outside reference coverage, an amber tentative prediction is shown; the supported decision remains inconclusive and reliability is unverified. Invalid/unsupported structures still return errors. Each prediction estimates the historical screening label and requires independent experimental confirmation.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://molgraph-screen.vercel.app/#generate"><strong>Generate</strong></a>
      <p>Reuse a seed to reproduce a sample. Inspect the 2D structures and export them as CSV.</p>
      <a href="docs/screenshots/generate.png"><img src="docs/screenshots/generate.png" alt="Seed 42 produces a gallery of structures with training match flags and a CSV export"></a>
    </td>
    <td width="50%" valign="top">
      <a href="https://molgraph-screen.vercel.app/#batch"><strong>Batch</strong></a>
      <p>Import up to 32 rows. Inspect scores and errors in the same order as the input.</p>
      <a href="docs/screenshots/batch.png"><img src="docs/screenshots/batch.png" alt="Five-row CSV with three scored rows and two explicit validation errors"></a>
    </td>
  </tr>
</table>

## Test cases

[Download the sample CSV](https://raw.githubusercontent.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction/main/tests/fixtures/screening.csv) or [view its five rows](tests/fixtures/screening.csv). In [Batch](https://molgraph-screen.vercel.app/#batch), select **Import CSV**, then **Analyze batch**. Expect **5 rows · 2 errors**. Select **Export CSV** and compare the results below.

| Case | Input or action | Expected result |
|---|---|---|
| Reference molecule | Row 1, caffeine | The scores match the Predict view. This release displays 1.79% for Morgan and 2.35% for the GNN. |
| Equivalent inputs | Rows 2 and 5, `CCO` and `OCC` | Both normalize to `CCO` and receive identical scores. Both rows remain in the export. |
| Multiple fragments | Row 3, `CC.O` | The app explains that mixtures and salts are outside scope. Both score fields stay empty. |
| Invalid syntax | Row 4, `C1CC` | The app reports `Invalid SMILES` and still scores row 5. |
| Repeatable generation | Run [Generate](https://molgraph-screen.vercel.app/#generate) twice with seed `42` | Each run makes 12 attempts. The exported structures appear in the same order for this release. |
| Input limits | Submit 32 rows, then 33 | The first batch runs. The UI blocks the second and the API returns HTTP 422 if called directly. |

The [browser tests](tests/browser_smoke.py) use this same file at 1,440 and 390 px. The [API tests](tests/test_api_contract.py) also cover the 24 KiB boundary, seed limits, busy responses and recovery after an inference failure. The [pipeline tests](tests/test_pipeline.py) cover data isolation, model parity, corrupt artifacts, abstention and reproducibility.

## Measured results

The training pipeline chose the primary model by **validation average precision (AP)** before evaluating the test set. The [interactive benchmark](https://molgraph-screen.vercel.app/#benchmark) shows the precision–recall curves and lets you download the report.

| Model | Validation AP | Test AP | ROC AUC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Morgan + logistic regression** | **0.284** | **0.298** | **0.779** | 0.484 | 0.278 | 0.353 | 0.0226 |
| Bond-aware GNN | 0.222 | 0.136 | 0.707 | 0.400 | 0.093 | 0.150 | 0.0253 |

[![Benchmark showing the precision–recall curves, base rate and metrics for both models on the held-out test set](docs/screenshots/benchmark.png)](https://molgraph-screen.vercel.app/#benchmark)

Of 3,948 test structures, 108 were positive (2.74%). The paired 95% scaffold bootstrap interval for the AP difference, Morgan minus GNN, was +0.049 to +0.270. This comparison covers one curated split with no external cohort.

<details>
<summary><strong>Data audit, decision counts and coverage</strong></summary>

The [raw CSV](data/raw_data/HIV_data.csv) contains 41,127 records and 1,443 positives. Curation excluded 3,993 records, including 308 positives. The remaining 37,134 structures share no scaffold groups across partitions. The filtering and split differ from the official OGB protocol. See the [code and population audit](docs/REVIEW.md).

| Partition | Structures | Positive | Scaffold groups | Purpose |
|---|---:|---:|---:|---|
| Train | 26,569 | 792 | 12,112 | Fit both classifiers and the independent generator |
| Validation | 3,449 | 129 | 1,686 | Choose checkpoint, model, cutoff and similarity rule |
| Calibration | 3,168 | 106 | 1,755 | Fit score transforms |
| Test | 3,948 | 108 | 1,682 | Evaluate the frozen release |

At the primary cutoff of 0.21269, the model found 30 positives and produced 32 false alarms. The coverage gate withholds supported decisions on 200 low-similarity structures, including three positives. Their raw model threshold estimates are exposed separately and are not validated class decisions. It identifies exact training matches separately.

| Evaluation | True positives | False positives | False negatives | True negatives |
|---|---:|---:|---:|---:|
| All 3,948 rows | 30 | 32 | 78 | 3,808 |
| 3,748 decisions after abstention | 30 | 30 | 75 | 3,613 |

The [five-epoch comparison of the original GNNs](docs/ablation.json) used validation data only.

</details>

<details>
<summary><strong>Generator evaluation and limitations</strong></summary>

A GRU learned SELFIES sequences from 23,017 eligible training structures without activity labels. With seed `2026`, 512 attempts yielded 498 distinct accepted structures. Two exceeded the length limit, seven fell outside the generator scope and five failed decoding or chemistry checks. None exactly matched a classifier training structure.

Generated structures had a lower median mass. Rings with more than eight atoms occurred in 21.1% of generated structures and 1.8% of an equal-sized training sample. Absence from the training set cannot establish novelty, feasibility or activity. See the [distribution analysis](docs/RESEARCH.md#e-evaluate-generation-as-a-distribution) and [raw diagnostics](docs/generation.json).

</details>

## Run locally

The repository includes the trained release. Start the app from the repository root with **Python 3.12**. On Windows PowerShell, replace the activation line with `.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r web/requirements.txt uvicorn==0.52.1
python app.py
```

Open [localhost](http://127.0.0.1:8000). To check the API, run these commands in a second terminal. The second response contains two matching predictions and a `multiple_fragments` error at index 1.

```bash
curl http://127.0.0.1:8000/api/lab
curl --request POST http://127.0.0.1:8000/api/lab \
  --header 'Content-Type: application/json' \
  --data '{"op":"predict","smiles":["CCO","CC.O","OCC"]}'
```

For offline JSON Lines output, activate the same environment and run `printf 'CCO\nCC.O\nOCC\n' | python inference.py`. See the [API contract](docs/ARCHITECTURE.md#api-contract) for request schemas, coverage rules and error codes.

## Verify the release

The commands below use the Linux CPU build of PyTorch. On other platforms, use a compatible PyTorch 2.8.0 build. Run them in the active environment from the repository root.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements.txt ruff==0.17.8 playwright==1.62.0
python -m playwright install chromium
ruff check .
python -m pytest -q
python tests/browser_smoke.py
```

To reproduce the [CI data checks](.github/workflows/research.yml), choose a fresh output directory. These commands rebuild the partitions and compare them with the packaged release.

```bash
python -m pipeline.data --out runs/check/split
python -m pipeline.verify --data runs/check/split
```

Refresh all four README images with `python tests/browser_smoke.py --screenshots`. The screenshots come from the local app running the checked-in release. The default browser test leaves the images unchanged.

<details>
<summary><strong>Train from the raw CSV and reproduce the experiments</strong></summary>

```bash
python main.py --run runs/experiment
python -m pipeline.verify --data runs/experiment/split --release runs/experiment/release
python -m pipeline.profile_generation --data runs/experiment/split --release runs/experiment/release
python -m pipeline.ablate --data runs/experiment/split --out runs/experiment/ablation
python -m pipeline.audit_legacy
PYTHONPATH=. python tests/latency.py
```

Use a new run directory each time. Pass `--csv` to `main.py` for a local file with the same schema and endpoint. The training command curates data, fits the classifiers and generator, evaluates the release and records rejected IDs, splits, versions and checksums. A failed stage exits with a nonzero code and preserves prior work. The final four commands provide optional diagnostics. [Local latency](docs/latency.json) excludes networking, cold starts and concurrent traffic.

Two complete CPU runs in the same environment produced byte-identical release bundles for `433f163b71a7`. Inspect the [report](web/release/report.json), [model metadata](web/release/metadata.json), [checksums](web/release/manifest.json) and [replay record](docs/replay.json).

</details>

<details>
<summary><strong>Deploy to Vercel or migrate from the original project</strong></summary>

Set the Vercel root to `web/` with the Other preset and `public` output. Deploy the API, snapshot and release together. For a replacement, stage the verified release on a branch, refresh the diagnostics and snapshot, then repeat the data, API and browser checks.

```bash
python -m pipeline.profile_generation --data runs/experiment/split --release web/release > docs/generation.json
python -m pipeline.site
```

Review [release and operations](docs/ARCHITECTURE.md#release-and-operations) for rollback, monitoring and controls needed before accepting private workloads.

The former `main.py --mode` commands, standalone trainers, Optuna and oversampling scripts, pickle loader and Streamlit entry point are retired. [The original code](https://github.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction/tree/ca19da3f9314e4f3dbfb94af145dd4897b80e4c5) requires its own weights. Original GNNs remain available for ablations. Old splits, plots and cached graphs stay in the repository for provenance. A sparse checkout can exclude `data/split_data/processed`.

</details>

## Project guide

| Start here | What it covers |
|---|---|
| [System architecture](docs/ARCHITECTURE.md) | Data flow, graph representation, calibration, inference and deployment |
| [Research review](docs/RESEARCH.md) | Papers, design tradeoffs, evidence gaps and next experiments |
| [Engineering audit](docs/REVIEW.md) | Problems in the original pipeline, corrections and remaining risks |
| [Engineering brief](docs/BRIEF.md) | Scope, deliverables and acceptance criteria |

For education and research. See [MoleculeNet data attribution](data/README.md) and the [DM Sans license](web/public/font-license.txt).
