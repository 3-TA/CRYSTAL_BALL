CRYSTAL BALL / NVDA DASHBOARD v4
================================
Install: extract the files into NVDA beside main.py, replacing existing dashboard files.
Requires the previously installed Event Pipeline Update. No new external dependencies.
Launch using launch_dashboard.bat or python dashboard.py.

VIEWS
-----
Workflow: a guided model-development loop and a separate event-review path.
Commands: all 24 original commands, grouped by purpose, with no Next navigation.
Switch using the radio buttons in the top-left. Dark mode and hover help remain.

MODEL DEVELOPMENT (one round)
-----------------------------
Train classifier -> Evaluate detector -> Screen candidates -> choose Improve model
or Review candidates. If you already trained the model, start with Evaluate.
Improve model -> Export training batch -> upload the blind CSV to ChatGPT -> save
its returned labelled CSV -> Next -> Merge returned labels -> Next -> Train.
The raw export is not training data; the returned CSV must contain valid labels
for exactly the exported article IDs and matching normalized headlines.

Evaluate uses the existing 270-headline development audit (106 event labels),
not the training CSV. Weighted recall and precision are estimates of headline
classification, not verified facts or unseen story-level test performance. The
benchmark has been reused for development; do not train on it.

FILES AND RESUMING
------------------
The latest successful export is recorded in dashboard_workflow_state.json.
Exports and merged training files receive unique date/time names. Next is enabled
only after a successful run whose recorded inputs/outputs still match; changing
settings or replacing files can require rerunning a step. The current view and
step are saved. The returned CSV is matched by exact ID set + normalized headline
and valid labels, not by filename alone. The dashboard scans project datasets,
predictions, root and the standard Downloads folder. If you save the return
elsewhere, use Browse once; matching selections are remembered. Find returned CSV
refreshes discovery. A missing/blank/wrong-batch reply cannot advance the guided
merge. If a batch predates installation of v4, use the Commands view to merge
that explicit existing input or generate a fresh tracked export.
On first use, the dashboard attempts to match the trusted local active model's
stored label provenance to a dataset. If this fails, it suggests the largest
valid ChatGPT-labelled dataset, which you should confirm. Later it remembers
successful training/merge inputs. The model path, screening settings, candidate
and full-screen paths, merged training path, review store and verified feed are
carried forward. Advanced custom paths are still editable. Direct command-list
runs update relevant shared paths but are not a substitute for guided ordering.

EVENT REVIEW (not training)
---------------------------
Screen candidates -> Review candidates -> Export review batch -> upload to
ChatGPT -> save returned labelled CSV -> Import reviewed labels. Repeat the
export/import loop for additional candidates. Proceed to verification only when
ready. Default screening excludes training labels; enable Include labelled and
rescreen if you want the entire archive reviewed. Semantic labels classify
claims, not factual truth. Export source verification queue -> manually or
externally verify the evidence and fill its CSV -> Build verified event feed ->
Build verified snapshot. No automatic source verification is implemented here.
API review remains available in Commands. It is optional and separately billed.

OUTPUTS
-------
Current detector: candidate_screen.csv, event_candidates.csv, candidate_benchmark.csv.
Legacy diagnostics: archive_predictions.csv, event_review_queue.csv,
independent_label_review.csv. All are regenerable; legacy outputs are optional
if not using legacy tools (Ollama review sampling may use its queue). Do not
delete the training datasets or reserved audit in data/news/datasets.

Dashboard-only update: does not change detector thresholds, benchmark, SQLite,
model, existing datasets, or CLI implementations. Existing theme preferences
are retained. To reset only workflow navigation/path history, close the dashboard
and rename dashboard_workflow_state.json; this does not delete project data.
