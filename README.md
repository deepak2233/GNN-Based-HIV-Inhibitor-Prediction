# MolGraph · HIV screening research

[Live workspace](https://molgraph-screen.vercel.app/) · [Benchmark](https://molgraph-screen.vercel.app/#benchmark) · [Code audit](docs/REVIEW.md) · [System design](docs/ARCHITECTURE.md) · [Research review](docs/RESEARCH.md) · [Engineering brief](docs/BRIEF.md)

MolGraph predicts the historical DTP HIV screen label for supported small molecules. It compares a fingerprint classifier with a bond-aware graph neural network and includes an independent SELFIES generator. Explore examples, rotate a computed conformer, inspect 2D diagrams, submit a batch or download the measured results.

**Research use only.** The primary model missed 78 of 108 positives before abstention. Scores cannot establish inhibition in a new experiment, mechanism, clinical benefit or safety. The generator never uses activity labels. Its samples have a measurable ring-size bias. Submit only public, non-confidential inputs to the hosted app.

## Measured results

Release `433f163b71a7` was rebuilt from the repository CSV. Two full runs on the same CPU environment produced byte-identical release bundles. See [report.json](web/release/report.json), [metadata](web/release/metadata.json), [checksums](web/release/manifest.json) and [replay details](docs/replay.json).

| Model | Validation AP | Test AP | ROC AUC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Morgan + logistic regression | **0.284** | **0.298** | **0.779** | 0.484 | 0.278 | 0.353 | 0.0226 |
| Bond-aware GNN | 0.222 | 0.136 | 0.707 | 0.400 | 0.093 | 0.150 | 0.0253 |

Validation average precision selected Morgan. Test metrics cover all 3,948 retained test rows. Prevalence was 2.74%. The paired 95% scaffold bootstrap interval for the AP difference was +0.049 to +0.270. This is one split, with no external cohort. A five-epoch [validation comparison of the original GNNs](docs/ablation.json) is reported separately.

The primary F1 cutoff was 0.21269. Before coverage checks, counts were 30 true positives, 32 false positives, 78 false negatives and 3,808 true negatives. The service abstains on 200 weakly supported test structures, including three positives, leaving 30 TP, 30 FP, 75 FN and 3,613 TN among 3,748 decisions. An exact training match is marked explicitly.

| Partition | Structures | Positive | Scaffold groups | Purpose |
|---|---:|---:|---:|---|
| Train | 26,569 | 792 | 12,112 | Fit weights and training-only generator |
| Validation | 3,449 | 129 | 1,686 | Choose checkpoint, model, cutoff and similarity rule |
| Calibration | 3,168 | 106 | 1,755 | Fit post-hoc score transforms |
| Test | 3,948 | 108 | 1,682 | Report locked results |

The raw CSV has 41,127 records and 1,443 positives. Curation excluded 3,993 records, including 308 positives. There is no shared scaffold group between the new partitions. This curated protocol differs from the official OGB benchmark. [See population changes and the legacy audit](docs/REVIEW.md).

### Structural generation

A GRU trained on 23,017 training structures generated 498 unique eligible structures from 512 attempts with seed 2026. Two draws exceeded the length cap, seven fell outside generator scope and five failed decoding or the shared chemistry checks. None matched the classifier training set exactly. Compared with an equal-sized training reference, generated molecules had lower median mass and an excess of large rings (21.1% versus 1.8%). [See the full structural comparison](docs/RESEARCH.md#e-evaluate-generation-as-a-distribution).

## Run locally

From the repository root use Python 3.12. The lightweight server uses the checked-in release. No model downloads or training are needed to explore it.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r web/requirements.txt uvicorn==0.52.1
python app.py
```

Open [localhost](http://127.0.0.1:8000). On Windows PowerShell use `.venv\Scripts\Activate.ps1`. The version endpoint is `GET /api/lab`. Use [the API contract](docs/ARCHITECTURE.md#api-contract) for JSON payloads and error behavior.

```bash
printf 'CCO\nCC.O\nOCC\n' | python inference.py
curl --request POST http://127.0.0.1:8000/api/lab \
  --header 'Content-Type: application/json' \
  --data '{"op":"predict","smiles":["CCO","CC.O","OCC"]}'
```

## Rebuild from raw data

The commands below use a CPU PyTorch wheel on Linux. Use an appropriate PyTorch distribution on other platforms. The default CSV is [HIV_data.csv](data/raw_data/HIV_data.csv). Pass `--csv` to use another local file with the same endpoint and schema. A run directory must be new. Runs never modify the live release.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements.txt
python main.py --run runs/experiment
python -m pipeline.verify --data runs/experiment/split --release runs/experiment/release
python -m pipeline.profile_generation --data runs/experiment/split --release runs/experiment/release
python -m pipeline.ablate --data runs/experiment/split --out runs/experiment/ablation
python -m pipeline.audit_legacy
```

The main command executes curation, fitting, generator training and release evaluation. It records inputs, package versions, hashes, partition audits, rejected record IDs, fitted models and final metrics. The last three commands above are optional diagnostics. A failing stage returns a nonzero exit and leaves prior work available for inspection. Use a new run ID for retries.

## Verify and deploy

```bash
python -m pip install ruff==0.17.8 playwright==1.62.0
python -m playwright install chromium
ruff check .
python -m pytest -q
python tests/browser_smoke.py
PYTHONPATH=. python tests/latency.py
```

The local suite covers curation, isolation, invalid input, partial batches, corruption, unknown model arguments, singleton training, serving parity and deterministic sampling. Browser tests exercise desktop and mobile prediction, sampling and CSV flows. [Local latency](docs/latency.json) excludes networking, cold starts and concurrent traffic.

Deploy `web/` as the Vercel project root with the Other preset. Keep the bundle, static snapshot and API together. For an approved replacement, stage its release files on a branch, run `python -m pipeline.profile_generation --data runs/experiment/split --release web/release > docs/generation.json` and `python -m pipeline.site`, then verify the data, artifacts and tests before deployment. See [release and operations](docs/ARCHITECTURE.md#release-and-operations) for rollback and outstanding production requirements. The [CI workflow](.github/workflows/research.yml) checks a reconstructed split against the released model.

### Migration

The former `main.py --mode` commands, standalone trainers, Optuna scripts, oversampling script, per-row pickle loader and Streamlit entry point are retired. Historical code is available at [ca19da3](https://github.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction/tree/ca19da3f9314e4f3dbfb94af145dd4897b80e4c5). Old weights are incompatible. Original GNN classes remain available for ablations. Old split CSVs, plots and the large tracked graph cache remain for provenance and do not feed the new models. Exclude `data/split_data/processed` when making a sparse checkout.

Data provenance follows the repository's [MoleculeNet attribution](data/README.md). The project retains its educational and research scope. DM Sans is redistributed with its [font license](web/public/font-license.txt).
