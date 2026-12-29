# Engineering brief

Act as the principal ML architect responsible for the [HIV screening repository](https://github.com/deepak2233/GNN-Based-HIV-Inhibitor-Prediction). Audit the existing system at an immutable revision, then implement, train, test and deploy a research release. Deliver working code and measured evidence with the design. Challenge architectural assumptions whenever the data contradict them.

## Scope and outcomes

1. Trace the entire path from the raw CSV through labels, graph construction, split logic, imbalance handling, tuning, evaluation, checkpoints, inference and the user interface. Identify defects by source location, severity, consequence and corrective action. Reconcile documentation and plots with the data on disk.
2. Review primary research on molecular evaluation, fingerprint baselines, message passing, calibration and generative chemistry. Explain which decisions each source informs, where it could fail, and which claims the project can test.
3. Define a reproducible input contract. Audit malformed rows and conflicting labels, preserve stereochemistry and provenance, document unsupported chemistry and quantify resulting selection bias. Isolate molecular groups across training, model selection, calibration and final evaluation.
4. Compare a conventional fingerprint baseline with a bond-aware network. Keep the original architectures available for controlled validation. Lock the model choice and decision rule before evaluating the holdout. Report average precision, ROC AUC, calibration, confusion counts, uncertainty, coverage and consequences of missed positives.
5. Add an independent generative experiment using only training structures. Measure acceptance per attempt, uniqueness, training overlap, diversity and distribution shift. Keep activity scores out of generation and clearly distinguish simulated structures from experimental evidence.
6. Design offline training, immutable artifacts, lightweight inference, error handling, monitoring and rollback as an end-to-end system. Implement bounded single and batch requests, input validation, artifact verification and tests for parity across training and serving.
7. Deliver a responsive Vercel application with molecular visualization, CSV import and export, seeded generation, benchmark evidence and limitations. Test mobile and desktop, then verify the deployed service. Keep changes reviewable in a branch and pull request.
8. Separate measured results, design proposals, unverified assumptions and release blockers. Never infer clinical benefit, safety, potency or target mechanism from the label. Report failures directly and explain the next experiment that could change the decision.

## Acceptance evidence

Provide the diff, source and release identities, training command, split counts and checksums, model comparison, generator diagnostics, automated and browser test results, architecture diagram, release runbook, limitations and live URL. Treat independent validation and operational readiness as separate decisions.
