CRYSTAL BALL / NVDA — SEMANTIC CLASSIFIER EXPERIMENT v1
======================================================

INSTALL
Close dashboard. Extract this update into NVDA, replacing the indicated Python
and schema files. Requires the previous baseline audit update and its frozen
CSV/JSON files. This update does not change SQLite, active_tfidf, predictions,
training CSVs, workflow preferences or frozen benchmark datasets.

ONE-TIME OPTIONAL DEPENDENCIES
If sentence-transformers and torch already work in the Python environment you
use for NVDA, skip installation. Otherwise open CMD in NVDA and run:

  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -r requirements_semantic.txt

Use the same interpreter as launch_dashboard.bat (python). Existing project's
scikit-learn==1.8.0 should remain installed; if the original requirements are
missing install them first. The dashboard itself remains standard-library-only.
No OpenAI API, Ollama server or GPU required. Initial encoder download requires
internet access to Hugging Face; inference is local. Downloaded weights and
cached vectors are reused. An existing package installation can be used; the
exact versions and pinned encoder revision are recorded in each report.

RUN
Open dashboard -> Commands -> Classifier -> Compare semantic classifiers.
Leave all fields blank/default: 4 CPU threads, 32 headlines per batch.
Click Run command. Alternatively:

  python main.py news compare-semantic

If offline after the first successful download: --offline. This permits local
cached model files only. --baseline-only is a troubleshooting option that
requires no semantic dependency; it is NOT the full comparison.

OUTPUT
Terminal gives each model's raw event, default candidate, development-calibrated
union and calibrated binary-only results. 'selected' is weighted fraction of
the benchmark selected, NOT a full archive candidate count. No full archive
screening or world-state changes are performed by this experiment.
Each run writes a new timestamped folder under data/news/evaluation/semantic_v1.
Send the terminal output and semantic_summary.json from the path printed at end.
Also saved: development/test rows and scores, threshold grids, locked selection,
and experimental joblib bundles with fitted classifiers and feature metadata.
Do not replace active_tfidf/classifier.joblib with any experimental bundle:
these have a different format and are deliberately not integrated with deployment.

METHOD
Same 596 audited historical training headlines, 215 historical development and
200 later test headlines as audit-baseline. Existing frozen manifest validates
IDs, headlines, publication dates, weights and detected group separation.
TF-IDF fits word/character vocabulary only on train. MiniLM embeddings are
frozen, L2-normalized, 384-dimensional. Hybrid concatenates normalized lexical
and semantic blocks with equal block norms (for nonempty lexical rows).
All branches fit the same logistic regression configuration (C=10) for five
classes, and a second class-balanced binary event/non-event logistic regression.
Two screening policies: existing focused union (including existing rule signals),
and binary-only. Both use dev-only threshold grids; select smallest weighted
workload subject to >=95% dev recall, tie-break by recall then precision.
Lock model/policy/thresholds before computing test metrics. Scores are not
calibrated probabilities. Cache uses exact ordered text, encoder revision and
software versions. Never uses test labels in training or selection.

LIMITATIONS
Later test is already inspected, not fresh final validation. Headline labels
are subjective, story groups approximate, test concentrated late in 2026.
A new independent test is needed before deployment. Not a fact verification
system. Do not train on the benchmark. No automatic promotion or threshold
updates. Actual encoder download/inference was not tested in the authoring
container (network unavailable); TF-IDF parity and synthetic-vector integration
were tested. Windows runtime not tested. Do not interpret synthetic test output
as model quality. No new training labels are required for this experiment.
