"""Restore original non-news data into the reorganised NVDA database.
Run from NVDA root with this script and its companion SQLite file extracted there.
Close other processes using the database first. Existing rows win on key conflicts.
"""
import argparse
import sqlite3
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=Path('data/world_state/world_state.sqlite'))
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().with_name('original_world_state.sqlite'))
    args = parser.parse_args()
    target, source = args.database.resolve(), args.source.resolve()
    if not target.is_file() or not source.is_file() or target == source:
        parser.error('Source and target must be different existing SQLite files.')
    tables = ('fundamentals', 'macro', 'prices', 'events', 'documents')
    with sqlite3.connect(target.as_uri()+'?mode=rw', uri=True) as db:
        db.execute('ATTACH DATABASE ? AS old', (source.as_uri()+'?mode=ro',))
        plans = []
        for table in tables:
            dest = [r[1] for r in db.execute(f'PRAGMA main.table_info({table})')]
            orig = {r[1] for r in db.execute(f'PRAGMA old.table_info({table})')}
            if not dest or not set(dest).issubset(orig):
                raise RuntimeError(f'Incompatible table: {table}')
            columns = ','.join('"'+c.replace('"','""')+'"' for c in dest)
            where = " WHERE source='sec_submissions' AND event_type='filing'" if table == 'events' else ''
            plans.append((table, columns, where))
        backup = target.parent / 'backups' / ('before_financial_restore_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.sqlite')
        backup.parent.mkdir(exist_ok=True)
        with sqlite3.connect(backup) as out:
            db.backup(out, name='main')
        print('Backup:', backup)
        with db:
            for table, columns, where in plans:
                before = db.execute(f'SELECT COUNT(*) FROM main.{table}').fetchone()[0]
                db.execute(f'INSERT OR IGNORE INTO main.{table} ({columns}) SELECT {columns} FROM old.{table}{where}')
                after = db.execute(f'SELECT COUNT(*) FROM main.{table}').fetchone()[0]
                print(f'{table}: {before} -> {after} (+{after-before})')
            result = db.execute('PRAGMA main.integrity_check').fetchall()
            if result != [('ok',)]:
                raise RuntimeError(f'Integrity check failed: {result}')
        print('Restored financial data. Existing news and classifications were not modified.')
        print('Run python main.py --state-only to refresh your snapshot.')

if __name__ == '__main__':
    main()
