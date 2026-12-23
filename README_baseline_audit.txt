CRYSTAL BALL — FROZEN BASELINE AUDIT v1

Install in NVDA root on top of Event Pipeline Update and Dashboard v4.
Close the dashboard and back up NVDA before extracting. Replace only the
provided source files. No existing model, SQLite file or prediction CSV is
included. No additional packages needed (existing sklearn/joblib required).

Dashboard: Commands > Classifier > Run baseline audit experiment > Run command.
Keep all options blank/default. Alternative: python main.py news audit-baseline
The experiment validates its frozen CSVs (SHA-256), article IDs, dates, titles
and group separation. It trains two separate classifiers on identical 596 IDs,
calibrates on development only, locks both threshold settings, then reports
metrics on the later test. Outputs are in data/news/evaluation/audit_v1/.
The active model, predictions and database are untouched. Repeated runs replace
only these experimental outputs. Do not optimize thresholds on test outcomes.

DATASET GUIDE (data/news/datasets/)
training_label_audit_1000.csv: full audit, previous labels, changes, context flags,
  grouping and exclusion reasons. For inspection, not training.
news_chatgpt_1000_audited_labelled.csv: all 1,000 provisional labels, including
  flagged and withheld articles. For preservation, NOT for this experiment.
news_audited_historical_train.csv: only 596 eligible reviewed training rows.
nvda_historical_development.csv: 215 rows from previous 270-headline audit,
  restricted to historical groups; original weights retained for calibration.
nvda_chronological_test_200.csv: 200 later reference headlines; NEVER train on it.
  100 selected and 100 rejected by the OLD 1,000-label detector, used solely as
  frozen sampling strata. 62 context-dependent labels are flagged uncertain.
nvda_story_group_manifest.csv: 13,600 source article IDs, normalized-headline
  proxy grouping and date partition. Not verified event/story identifiers.
nvda_audit_experiment_manifest.json: hashes and fixed split metadata.

Audit and split methodology: second-pass headline review, 114 revised labels;
254 context flags (181 excluded for uncertainty after date/group exclusions).
Exact normalized titles grouped across all dates; lexical near duplicates
within 14 days unioned using TF-IDF word 1-2 grams and char_wb 3-5 grams
(entity markers nvidia, nvda, jensen huang removed). Word cosine >= .58 plus
char cosine >= .65, or word >= .83, or char >= .85. Transitive components.
13,600 headlines form 12,971 proxy groups. Publication time (not actual event
or first-availability time) defines historical rows before 2026-09-17, embargo
2026-09-17 through 09-30, test from 2026-10-01. Training/development groups
cannot touch embargo/test. All old audit groups excluded from training.
Test sampling frame excludes groups containing previously reviewed training,
old audit or 120-spotcheck headlines. One seeded random representative per
remaining later proxy group (2,194 groups); 100 drawn from 733 old-selected
and 100 from 1,461 old-rejected groups. Weights 7.33 / 14.61 respectively.
These estimates apply to that representative frame, not all archive articles.
Test review_cluster is a coarse diagnostic family tag to highlight residual
story repetition, NOT a verified unique-event grouping. 93 such clusters.

Calibration: fixed focused-mode threshold grid 0..1 in .05 increments.
Choose smallest weighted development selection rate among settings meeting
95% development recall; ties prefer recall then precision then thresholds.
Legacy raw-event, strict-event, review and explicit-action signals retained.
Test evaluated only after both settings frozen. Labels are headline claims,
not source-verified or independent human ground truth. Development weights
are inherited and imperfect after filtering. 151/200 test rows in Nov 2026;
results are a later-window stress test, not an all-period production estimate.

Leakage guard: ordinary news train, targeted and merge-labels now exclude
known archive IDs/groups in frozen embargo/test period and development groups,
plus matching normalized headlines. The guard is approximate and cannot find
all paraphrases or new article IDs about a reserved story. Training with the
original full 1,000 labels is intentionally rejected while this protocol is
installed. Old active classifier can still run ordinary legacy screening but
must NOT be tested with this later test; use only audit-baseline. Keep the old
270 audit separately. Do not merge either evaluation file into training.
