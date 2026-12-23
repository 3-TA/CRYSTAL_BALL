"""Read the current SQLite archive and validate independent training labels."""
import csv
from contextlib import closing
import sqlite3
import random
from pathlib import Path
from .labels import LABELS


def clean_headline(row):
    title = row['title'].strip()
    publisher = (row.get('publisher') or '').strip()
    suffix = ' - ' + publisher
    return title[:-len(suffix)].strip() if publisher and title.endswith(suffix) else title


def archive_rows(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute('SELECT * FROM news_articles ORDER BY article_id')]


def read_labels(path, rows):
    source = {r['article_id']:r for r in rows}
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'article_id','headline','label'}.issubset(reader.fieldnames or []):
            raise ValueError('Label CSV requires article_id,headline,label')
        result = {}
        for r in reader:
            aid = r['article_id'].strip()
            if aid in result or aid not in source:
                raise ValueError(f'Duplicate or unknown training ID: {aid}')
            if ' '.join(r['headline'].split()).casefold() != ' '.join(clean_headline(source[aid]).split()).casefold():
                raise ValueError(f'Training headline mismatch: {aid}')
            if r['label'] not in LABELS:
                raise ValueError(f'Invalid label: {r["label"]!r}')
            result[aid] = r
    return result


def sample_rows(rows, count, seed):
    if count is None:
        return list(rows)
    if not 0 < count <= len(rows):
        raise ValueError(f'Count must be between 1 and {len(rows)}, got {count}')
    return random.Random(seed).sample(list(rows), count)


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
