CRYSTAL BALL / NVDA - EVENT PIPELINE UPDATE
==========================================
Install: close dashboard. Extract this ZIP directly into the existing NVDA
folder beside main.py, allowing code files to be replaced. Do not delete or
replace your data folder. The only data file included is the reserved audit CSV.
The dashboard is still launched with python dashboard.py or launch_dashboard.bat.
No additional dependencies beyond your existing requirements are needed.

START HERE
1. Keep your existing 500-label ChatGPT model. If necessary retrain explicitly:
   python main.py news train --labels data/news/datasets/news_chatgpt_500_labelled.csv
   Confirm "Trained on 500 of 500 independent labels". No retraining is required
   if your active model is already correct.
2. Dashboard > Event pipeline > Evaluate candidate detector. Use focused.
   python main.py news evaluate --profile focused
3. Dashboard > Event pipeline > Screen event candidates.
   python main.py news candidates --profile focused
   Include labelled checkbox / --include-labelled also screens already-labelled
   training examples, useful for complete historical coverage.
   Output: event_candidates.csv (ranked) and candidate_screen.csv (all scored
   articles) in data/news/predictions. SQLite is not changed.
   Focused is default; broad selects additional action-keyword headlines.
   Both multiclass and binary thresholds are in [0,1]. Scores are uncalibrated.
   The binary detector is refit on the active model's training labels each run.
4. Dashboard > Event pipeline > Export semantic review batch.
   python main.py news review-export --count 200
   Upload semantic_review_input.csv to ChatGPT and request blind labels:
   return article_id,headline,label,reason,label_source,prompt_version,
   optionally event_kind,needs_review. Same five classes as strict-v2.
   Import returned CSV using Import semantic labels:
   python main.py news review-import --labels path/to/returned.csv
   Existing reviewed IDs are skipped on the next export. A conflicting review
   requires --replace. The semantic_review.csv store is NOT verified news.
   OPTIONAL AUTOMATED REVIEW:
   Set OPENAI_API_KEY in your local environment (do not put it in a CSV or chat).
   Dashboard > Review candidates with OpenAI API; specify an available model ID
   supporting structured output (https://platform.openai.com/docs/models).
   python main.py news review-api --api-model YOUR_MODEL_ID --count 100
   Uses public headline text and ID only, stores validated batches atomically,
   resumes by skipping completed IDs, and prints usage. API usage is billable
   separately from ChatGPT Plus. No API call occurs during screening/evaluation.
   Failed batches do not overwrite successfully completed batches.
5. Source verification:
   python main.py news verify-export
   Opens no external sources; creates verification_queue.csv with blank fields.
   Check the actual evidence, distinguish event date from article date, fill
   verification_status=verified, event_date=YYYY-MM-DD, verified_at=ISO datetime
   with timezone, evidence_url, story_key (same for duplicates), verification_notes.
   Leave uncertain reports unverified. Use a distinct output file:
   python main.py news verify-export --verification data/news/predictions/verification_queue.csv --output data/news/predictions/verified_event_feed.csv
   This deduplicates by explicit story key, NOT automatic fact checking.
6. Opt-in verified-only snapshot:
   python main.py --state-only --verified-news data/news/predictions/verified_event_feed.csv
   Or Build verified world state in dashboard. Snapshot excludes reports not
   available or verified by its as-of cutoff. Legacy --state-only and ordinary
   classify --all retain previous headline-only behavior; they do not automatically
   use the verified feed. Check news_evidence_mode in the output JSON.

TRAINING / ACTIVE LEARNING
- Export targeted training batch: python main.py news targeted --count 500
  Samples rule families, borderline binary scores and non-candidates. Excludes
  training IDs/headlines and the reserved audit. Blind CSV includes no predictions.
- Return independently labelled CSV as before, then merge:
  python main.py news merge-labels --labels path/to/new_labels.csv
  Defaults to base news_chatgpt_500_labelled.csv and output news_training_merged.csv.
  To merge further batches select --base explicitly. Inputs are never overwritten.
- Train on the merged CSV and rerun evaluation. Do not train on audit or benchmark.
  Default audit protection rejects overlapping IDs and normalized titles.

BENCHMARK
270 existing independent ChatGPT headline assessments, weighted using supplied
sampling weights. Reused benchmark, not a fresh test set; labels are not verified
human ground truth, exact duplicates excluded but near duplicates can remain.
Model trained on original 500 ChatGPT labels; 13,100 unseen article IDs:
  Legacy strict: 66 candidates, estimated recall 3.9%, precision 95.4%
  Raw multiclass: 343 candidates, recall 13.6%, precision 63.5%
  Focused: 1930 candidates, recall 86.9%, precision 63.1%
  Broad: 5684 candidates, recall 96.6%, precision 27.5%
These metrics evaluate candidate screening, not final semantic/verified event quality.

LIMITS
No real API request was made in testing; use a small paid pilot if you choose it.
Source verification is intentionally explicit; the software does not fetch or
validate evidence URLs. The verified snapshot is opt-in, not a migration of SQLite.
Embeddings comparison is deferred; this release adds a dedicated TF-IDF binary
classifier and keeps the existing five-class model compatible. No new labels have
been assigned as part of this implementation. Future training should use a fresh
independent audit once choices have been tuned on this benchmark.

Offline tests: python -m unittest discover -s tests -p test_candidate_pipeline.py -v
