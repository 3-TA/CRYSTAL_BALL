"""Central project locations; SQLite is the authoritative headline archive."""
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
NEWS_DATA = PROJECT_ROOT / 'data' / 'news'
DATASETS = NEWS_DATA / 'datasets'
MODELS = NEWS_DATA / 'models'
PREDICTIONS = NEWS_DATA / 'predictions'
LABELLED = DATASETS / 'news_ollama_subset_labelled.csv'
DEFAULT_MODEL = MODELS / 'active_tfidf' / 'classifier.joblib'
DATABASE = PROJECT_ROOT / 'data' / 'world_state' / 'world_state.sqlite'
