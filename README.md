# Crystal Ball — NVIDIA research archive

Three independent functions, one root CLI. SQLite is the sole source of the current archive (no duplicate archive CSV). All paths below are relative to the root `NVDA` folder.

## Setup

Use Python 3.12. Install dependencies: `python -m pip install -r requirements.txt`. On Windows use `py -3.12` instead if `python` resolves to an older interpreter. Ollama must be installed and running separately only when creating labels. `ollama pull qwen3.5:2b` if that model is not already present. A different installed model can be specified with `--model` on the Ollama command.

## Layout

```text
NVDA/
  main.py                       # command dispatcher
  ollama_labeler/               # slow independent training-data creation
    cli.py                      # sampling and resumable CSV append
    client.py                   # local Ollama request, strict prompt, parsing
  news_classifier/              # fast CPU TF-IDF training and inference
    cli.py                      # train / classify
    archive.py                  # SQLite read, label matching, sampling, CSV writes
    model.py                    # TF-IDF + logistic regression
    event_policy.py             # precision-first event evidence and gates
    labels.py                   # five canonical labels
    paths.py                    # central data locations
  world_state/                  # research collection and state construction
    news_classification.py      # model inference, preserve independent labels, gate events
    news_ingestion.py           # deduplication and DB persistence
    database.py                 # SQLite schema / migrations
    database_tools.py           # inspect/clear commands
    cli.py                      # world-state operations
    config.py, sources.py, source_parsers.py, http_client.py, state_builder.py
  data/
    world_state/
      world_state.sqlite        # authoritative archive + classifications + stories
      nvda_state_latest.json    # snapshot (headline candidates, not verified events)
      cache/                    # raw HTTP responses
    news/
      datasets/news_ollama_subset_labelled.csv # independent labels, 100 supplied
      models/active_tfidf/classifier.joblib    # fitted model + training IDs/label provenance
      predictions/
        archive_predictions.csv       # unseen articles only, 13,500 supplied
        event_review_queue.csv         # event-specific ambiguous candidates
        independent_label_review.csv   # all independent event labels + disagreements
  docs/event_audit.md
  tests/test_news_integration.py
```

## Commands

All commands run from the root. `--seed` gives reproducible random selection when the eligible archive is unchanged. Changing the seed changes the random sample. The supplied model is already trained on the original 100 independent labels and the supplied database already reclassified.

| Goal | Command |
|---|---|
| Preview random articles for independent labelling, no writes | `python main.py ollama label --count 100 --seed 42 --dry-run` |
| Add 100 NEW random labels via Ollama | `python main.py ollama label --count 100 --seed 42 --model qwen3.5:2b --workers 2 --reason true` |
| Start an entirely new independent label CSV | `python main.py ollama label --count 200 --output data/news/datasets/new_labels.csv --seed 7` |
| Add 100 random articles from the focused event-review queue | `python main.py ollama label --count 100 --from-review --seed 42` |
| Train on all current independent labels | `python main.py news train` |
| Train on a specified independently labelled CSV | `python main.py news train --labels data/news/datasets/new_labels.csv` |
| Train on 80 randomly selected independent labels (requires all five classes) | `python main.py news train --count 80 --seed 42` |
| Predict 500 randomly selected unseen headlines (CSV only) | `python main.py news classify --count 500 --seed 42` |
| Predict all unseen headlines and update SQLite/snapshot/CSVs | `python main.py news classify --all` |
| Rebuild SQLite/snapshot only with current model | `python main.py --news-reclassify` |
| Inspect labels and headlines | `python main.py --data-count inspect` |
| Rebuild world state offline | `python main.py --state-only` |
| Collect recent news | `python main.py --with-news --skip-sec --skip-macro --skip-prices` |
| Command help | `python main.py ollama label --help` / `python main.py news --help` / `python main.py --help` |

`python -m ollama_labeler ...` and `python main.py slm ...` also invoke the separate labeller. The former `news relabel` command is a compatibility alias. No old 3,000-label CSV, old model, or old 3,000-row training code is used.

### Labelling vs training vs inference

1. `ollama label` samples the SQLite raw headlines, excludes any IDs already in the specified output CSV, and sends only the headline to the local LLM. It never sends an old label, model score or event guess. It appends each success atomically, retaining progress on failures. `--count` means *additional* labels. `--from-review` samples IDs from the focused queue, not labels; it enriches rare event candidates and is not a representative random sample of the whole archive. Review any LLM labels manually before treating them as ground truth.
2. `news train` validates the label CSV by ID and headline, trains on all labels or `--count N` randomly sampled *already independently labelled* articles, and saves the model. Unlabelled articles cannot directly be training examples. The five labels must be represented. All IDs in the input label CSV (including independently labelled but unfitted rows when `--count` is used) are embedded as provenance and excluded from model prediction. If you append labels, retrain before classifying. Training updates the active model by default; it does not update the DB until inference or an automatic index rebuild. For an experiment use `--model-output data/news/models/experiment/classifier.joblib` and `news classify --count 500 --model data/news/models/experiment/classifier.joblib`. To use that experiment for future DB operations consistently, specify `--news-model` on world-state commands or retrain the default active model. A DB rebuild with the default model otherwise restores the default model's labels.
3. `news classify --count N` samples only unseen IDs and writes `random_sample_predictions.csv` without touching SQLite. Use `--output` to retain multiple CSVs. `news classify --all` predicts every unseen article, preserves the independent labels without sending those articles through TF-IDF, atomically replaces derived labels/stories, refreshes the snapshot and writes the full prediction and event review CSVs. It does not re-fetch news. Training rows do appear in SQLite with `label_source=training_label` but never in the prediction CSV. Different IDs with identical headlines may still be duplicate reports; this is not an independent evaluation set.

## Event policy and interpretation

The model uses unweighted logistic regression on TF-IDF (word/character features); 100 labels are too few to establish reliable precision or recall. Ordinary model event predictions require a score >= 0.50, a margin >= 0.15 over the runner-up, and a concrete material headline evidence match. These are provisional conservative gates, not calibrated probabilities or tuned to a target event percentage. Failing events receive the best non-event label provisionally and enter review. Narrow explicit-action rules rescue clearly reported policy actions and first-party material announcements even if the model misses them. Such candidates are also marked for review. No rule can verify the facts or determine the underlying event date from headline text alone. Distinct story counts remain imperfect.

Original independent labels are preserved; an independent event label without sufficient evidence is kept as `event` for inspection but does not enter the event-story stream. `independent_label_review.csv` contains all independent event labels and rule disagreements for inspection. Edit the label CSV only after reviewing the source and retrain. `event_review_queue.csv` contains event disagreements, withheld predictions and rescue cases; `archive_predictions.csv` additionally exposes raw model label, score, event score, final label, reason and generic uncertainty flag. Scores for independent labels in SQLite are source markers (1.0), not model confidence. See `docs/event_audit.md` for actual audit findings and limitations.

## Tests

`python -m unittest discover -s tests -v` runs offline tests. Actual live Ollama calls, live downloads and Windows-specific Escape behaviour are not covered. Preserve your original ZIP as backup; this project removes obsolete model files, predictions, snapshots and backups derived from the previous classifications while preserving raw articles and search checkpoints in the current database.
