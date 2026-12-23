CRYSTAL BALL / NVDA — HISTORICAL EVENT CLASSIFIER
================================================
Purpose: classify historical company-news HEADLINES as event or not_event.
This component does not use prices, publication dates, date windows, historical
availability, world-state sequencing, or a cloud/local generative LLM.
Dates and source fields are carried through unchanged for later price analysis.

INSTALL (existing project)
1. Close dashboard and back up your NVDA folder.
2. Extract NVDA_historical_events_update.zip directly into the existing NVDA
   folder, replacing the named Python/dashboard files. No SQLite, old models,
   predictions or original label files are overwritten. The audited label CSV
   is included; keep your existing copy if you have since edited it.
3. Open launch_dashboard.bat. Hybrid is default; existing MiniLM dependencies
   from the previous comparison should already work. If not, use the CPU-only
   torch installation and python -m pip install -r requirements_semantic.txt.
   TF-IDF can run without the encoder; do not silently fall back to it.
4. Workflow: Train -> Next: Classify -> Classify archive -> Next: Inspect.
   Open results opens the latest output folder. Commands mode gives individual
   commands, including collection and data counts. Dark mode and hover help.

TRAINING
The default audited label CSV includes all 1,000 rows (277 event, 723 other).
The previous five classes map to event vs not_event; minor is not a material
   event under the existing labelling definitions. If that definition changes,
   revise labels accordingly. These reference labels are subjective, and
   254 headlines were flagged as potentially context-dependent in the audit.
Validation: random stratified grouped five-fold cross-validation on the labelled
sample; normalized duplicate headlines stay in the same fold. No chronology,
no dates in model input. Similar stories with different wording may still cross
folds, and the targeted sample is not representative of the whole archive.
The model is then fitted on ALL labels. Validation is not factual accuracy.
Default hybrid = lexical word/character TF-IDF + pinned MiniLM embeddings;
class-balanced logistic regression, cutoff 0.50. Scores are not calibrated
probabilities. Optional Compare all three uses identical folds; does not change
selected architecture or optimize threshold on held-out predictions.

OUTPUTS
New model: data/news/models/historical_binary/classifier.joblib
Training summary and out-of-fold validation_predictions.csv are in that folder.
Classifying writes a new timestamped folder under data/news/event_log/:
  article_classifications.csv: every article, source metadata, event score,
    model decision, final binary decision, independent-label source, event ID.
  historical_events.csv: positive event report groups, ticker, original time,
    original source URL, representative article, number of contributing reports.
  summary.json: run metadata, model fingerprint and counts.
latest.json points to the latest complete run. Older runs remain unchanged.
Independently labelled rows are included and their reference labels take
precedence over the in-sample model prediction; both are saved. Event-log
records are unverified claims; grouping is deliberately conservative: same
company, same normalized headline, same UTC publication day. Missing or
unresolved dates stay separate. Paraphrases and reports on different days
can still refer to the same event. Do not treat every row as a unique verified
real-world event. Feed dates may be wrong; source time remains unchanged.
No price-impact analysis is performed and SQLite is opened read-only.

MULTI-COMPANY INPUT
The current archive/collector and training sample are NVIDIA-specific. The new
classifier accepts SQLite rows for any entities and optionally --archive-csv
with article_id,entity,headline (or title),published_at plus optional publisher,
url,collected_at,available_at,metadata. IDs must be globally unique. Use a label
CSV with article_id,headline,label matching that archive. A model trained only
on NVDA is NOT validated for other companies; output flags unseen entities.
For new companies collect/import their archives and obtain representative labels.

COMMANDS
python main.py news train
python main.py news train --compare
python main.py news train --architecture tfidf
python main.py news classify --all
python main.py news inspect
python main.py news --help
python main.py legacy-news --help

Old five-class classifier, candidate screening, chronological audit, and API
review code are retained under legacy-news for reproducibility, not part of
this workflow. Old dashboard files/data are not required by the new dashboard.
The original world-state commands remain accessible; their legacy news tables
are not updated by the binary pipeline. Future price/event matching should use
historical_events.csv and article_classifications.csv, not legacy candidates.
