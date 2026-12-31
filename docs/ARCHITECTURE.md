# MolGraph system design

[Review](REVIEW.md) · [Research rationale](RESEARCH.md) · [Operating instructions](../README.md)

## Design decision

This is a retrospective screen-label classifier plus a separate, unconditional structural language model. One CPU training job and one stateless web function are sufficient for the measured workload. The browser serves a static snapshot for immediate examples. Submitted inputs go through the same chemistry library and the same weights used by offline evaluation. The serving deployment contains no PyTorch, fitting code or user-selected model paths.

## Offline data and model flow

```mermaid
flowchart TD
    R["Raw CSV and digest"] --> C["Validate rows and canonicalize"]
    C -->|Rejected| Q["Quarantine with reasons"]
    C -->|Accepted| S["Group by scaffold"]
    S --> T["Train"]
    S --> V["Validation"]
    S --> A["Calibration"]
    S --> H["Held-out test"]
    T --> F["Fingerprint and graph models"]
    T -->|Structures only| G["SELFIES language model"]
    F --> P["Select by validation AP"]
    V --> P
    A --> L["Fit sigmoid calibrators"]
    P --> L
    L --> D["Freeze thresholds and models"]
    V --> D
    D --> E["Evaluate packaged predictors"]
    H --> E
    G --> B["Evaluate generated structures"]
    B --> M["Research release"]
    E --> M
```

### 1. Chemistry and data contracts

[Data preparation](../pipeline/data.py) accepts a UTF-8 CSV with unique headers including `smiles` and `HIV_active`. Check the optional `activity` against CA/CM = 1 and CI = 0. Fail the run on inconsistent labels, malformed records, missing columns or changing source bytes. Keep record numbers relative to the CSV header. Record-level chemistry failures go to `excluded.csv`. Repeated canonical identities within one label collapse to one row. Discard the whole identity if labels conflict.

[Shared parsing](../web/engine/chem.py) strips surrounding whitespace, rejects additional tokens, CXSMILES, fragments, wildcard atoms, isotope or mapping annotations, radicals and unsupported bonds. Allow 2 to 100 heavy atoms, up to 512 input characters, formal charges from −2 to +2, and C, N, O, F, P, S, Cl, Br, I, B and Si. RDKit must sanitize the structure. Preserve isomeric identity. Canonical SMILES does not collapse all tautomer, protonation or parent forms. Preserve this restriction in model cards.

Group on non-chiral Bemis–Murcko scaffolds. All acyclic molecules share one key. Assign groups exceeding 5% of the curated population to training and distribute the rest with a seeded stable hash into seven training buckets and one bucket each for validation, calibration and test. This is label-blind, deterministic and approximately 70/10/10/10 before large-group handling. The actual counts are in the report. Hashing the group makes assignments insensitive to row order, though source and manifest digests still record ordering. Do not try different seeds in response to the observed test score.

Require class support in every partition, verify digests on reads, and [verify disjointness](../pipeline/verify.py) across row IDs, canonical structures and scaffold groups. The partitions are logically separated on disk. A regulated workflow would additionally restrict test storage and authorize a separate evaluator identity.

### 2. Selection and calibration

| Component | Implementation | Purpose |
|---|---|---|
| Fingerprint | Chiral 2,048-bit Morgan radius 2, sparse class-balanced logistic regression. Independent fits at C = 0.03, 0.3, 3.0. | A fast reference that can win model selection. |
| Graph | 33 atom features, 10 bond features, two directed edges per bond, hidden width 48, three residual neighborhood updates, mean and square-root-normalized sum readouts. | Connect bond chemistry to each message and avoid deleting atoms during pooling. |
| Training | Weighted binary cross-entropy, AdamW, gradient clipping, batches of 192. Maximum 25 epochs and patience 5 on validation AP. | Handle imbalance, including single-graph tails. Restore the best validation state. |
| Calibration | Logistic fit on raw scores from the separate calibration set. Positive slope required. | Learn an intercept after loss weighting. Calibration can degrade under distribution shift. |
| Operating point | Maximize F1 on calibrated validation scores, then serialize that cutoff per model. | Supply a reproducible default where no error costs were specified. This choice misses many positives. |

For each directed bond, add the projected bond state to the source atom state and apply ReLU. Sum messages at the receiving atom. Apply a two-layer MLP to its current state plus the incoming sum, add a residual and apply layer normalization. Concatenate the two graph-level summaries and emit one logit. Geometry is never a feature. The app's 3D conformer is illustrative.

The selected primary is fixed by validation AP. A positive-slope calibrator leaves ranking unchanged aside from ties. The threshold is an independent decision about classification. The report evaluates both frozen models through [the portable runtime](../web/engine/runtime.py) and includes a paired bootstrap of entire test scaffolds. That interval reflects test-group sampling within this run. Model refitting and split-to-split variation require separate experiments.

### 3. Independent generation

[Training](../pipeline/generate.py) receives training strings without labels. Limit generation training to neutral structures with 5–50 heavy atoms, exact canonical SELFIES round trips and at most 80 tokens. The fitted corpus contains 23,017 structures. The model uses a training-only vocabulary, 32-dimensional embeddings, one 64-unit GRU and next-token cross-entropy with padding masked. It trains for 12 fixed epochs. No test data, activity reward, target conditioning or feedback from the classifier enter the sampler.

Serving initializes a local seeded RNG and uses categorical sampling by Gumbel-max. Suppress padding and start tokens after initialization, stop at the end token, reject truncation and decoder failures, and reapply the chemistry and generator-domain checks. Deduplicate canonical outputs and flag matches to all 26,569 classifier training structures. Keep rejection counts, including unsuccessful attempts. Different batch sizes consume a different random stream. To replay a sample use the same release, seed and number of draws.

[Distribution diagnostics](../pipeline/profile_generation.py) compare a fixed draw to an equal-sized training reference. Small size, fewer scaffolds and excess large rings mean the present generator is an exploratory baseline. Interesting structures still require independent review. A classifier that learns one historical screen would give biased feedback if used to generate and judge its own candidates.

## Online request flow

```mermaid
flowchart TD
    UI["Vercel web app"] -->|Examples| X["Versioned static snapshot"]
    UI -->|JSON| A["FastAPI admission checks"]
    A -->|Invalid or busy| E["Bounded error response"]
    A -->|Predict| C["Shared RDKit parser"]
    A -->|Generate| G["Seeded SELFIES sampler"]
    G --> Q["Parse, deduplicate and count"]
    C -->|Invalid| I["Row-level reason"]
    C -->|Supported| F["Morgan and graph scores"]
    F --> D["Calibration and similarity check"]
    D -->|Outside coverage| U["Tentative threshold estimate; supported call null"]
    D -->|Within coverage| S["Threshold decisions"]
    Q --> R["Return results and release ID"]
    I --> R
    U --> R
    S --> R
```

### API contract

Use `GET /api/lab` for readiness. A successful response names the release and primary model. Send `application/json` to `POST /api/lab`. Extra keys are rejected. Both forms use the same endpoint.

```json
{"op":"predict","smiles":["CCO","CC.O","OCC"]}
```

The prediction response preserves zero-based input order, returns either a reason or the canonical SMILES, training match, similarity, similarity_threshold, abstention flag, scores and thresholds. Each trained model's `model_call` is the boolean threshold estimate (`score >= threshold`) for every valid input. The existing `call` is a coverage-gated boolean or null when `abstained` is true. Use `call` for supported decisions; `model_call` is a tentative estimate outside coverage. The additional fields are backward-compatible and do not change calibration, weights or benchmarks. A single valid input also returns descriptors, a structure diagram and optional 3D coordinates. Geometry is bounded by atom count, attempts and time, with a 2D fallback. The browser processes CSV columns locally and submits only the structures.

```json
{"op":"generate","seed":42}
```

Generation accepts an integer seed from 0 through 2,147,483,647. It attempts 12 draws, reports counts and returns only distinct eligible structures, potentially none. No activity claims accompany the output.

| Condition | Handling |
|---|---|
| Invalid JSON, content type or schema | HTTP 400, 415 or 422 |
| Payload over 24 KiB, more than 32 rows | HTTP 413 or 422 |
| Invalid structure in a valid request | HTTP 200 with per-row reason and no prediction for that row |
| Outside reference coverage | Numeric scores and tentative model_call returned; coverage-gated call remains null |
| Four active requests in one process | Excess requests receive HTTP 429. Bound retries with jitter. |
| Missing files, incompatible chemistry, nonfinite parameters or failed self-check | HTTP 503. Avoid retry loops and check release integrity. |

The coverage heuristic uses maximum chiral Morgan Tanimoto similarity to a fixed uniform sample of 2,048 training structures. A value below the fifth validation percentile, 0.22376, suppresses both supported decisions unless there is an exact training match. It does not suppress the raw threshold estimates, which are explicitly tentative outside coverage. Exact identity is checked against 128-bit prefixes of SHA-256 over canonical training strings. These hashes are not a privacy mechanism. Similarity to a sample underestimates or equals similarity to the entire set. This heuristic cannot guarantee statistical coverage.

## Release and operations

- Run offline using a new output directory. Reconcile class and rejection counts, compare the frozen release with reference results, validate model parity and inspect the generator profile. Keep trial directories out of Git. The release includes four numeric archives, metadata, report and their manifest.
- On a release branch place a verified bundle in `web/release`. Recompute `docs/generation.json` and run `python -m pipeline.site`. Test the complete unit and browser suites. The browser checks the live release ID against the static snapshot before displaying submitted results.
- Deploy only `web` to Vercel with the Other preset and `public` output. Exclude parent files. The isolated Python function includes `engine` and `release`. Verify the version endpoint, a public batch containing a rejected row, seeded sampling and the benchmark. Model fitting stays off the request path.
- Roll back the entire deployment to a previously verified build if integrity checks, health or score parity fail. Never combine older weights with a newer calibrator or snapshot. Keep the candidate offline until a regression is explained. The first release has no previous verified deployment to fall back to.
- Application handlers log operation, release, count and elapsed time at INFO, and exception type on failure. They do not intentionally log raw structures. Enable INFO collection and configure latency, error, rejection and abstention monitoring before accepting a service-level objective. Check platform retention separately.
- Before serving private workloads, add authenticated access, tenant quotas and global rate controls, protected artifact storage with signed provenance, controlled test access, deletion policies and end-to-end traffic tests. Per-process concurrency is local. No private-data retention, regulatory compliance or external validation is implied by the public deployment.
- For larger offline batches, partition source files by immutable run ID, use object storage and idempotent workers, and return a manifest of completed shards. Introduce a queue only after size or concurrency exceeds the synchronous contract. This scaling path remains a proposal.
