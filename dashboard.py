"""Crystal Ball / NVDA command dashboard. Place beside the project's main.py.

Python 3.10+; standard library only (Tkinter). The GUI delegates operations to main.py; schema discovery runs separately.
All actual work is delegated to main.py using the interpreter running this UI.
"""
from __future__ import annotations

import ctypes
import json
import math
from datetime import date, datetime
from urllib.request import urlopen
import os
from pathlib import Path
import queue
import shlex
import subprocess
import sys
import threading
import tkinter as tk
from dataclasses import dataclass, replace
from tkinter import ttk, messagebox, filedialog
from dashboard_workflow import Workflow, matches, labelled, stamp

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / 'main.py'

@dataclass(frozen=True)
class Field:
    label: str
    flag: str
    default: str | bool = ''
    kind: str = 'text'
    choices: tuple[str, ...] = ()
    required: bool = False
    help: str = ''
    project_default: object = None
    advanced: bool = False

@dataclass(frozen=True)
class Command:
    group: str
    name: str
    description: str
    args: tuple[str, ...] = ()
    schema: str = 'world'
    basic: tuple[str, ...] = ()
    advanced: tuple[str, ...] = ()
    overrides: tuple[tuple[str, str], ...] = ()
    terminal: bool = False
    warning: str = ''

    @property
    def help_args(self):
        return {'world': (), 'ollama': ('ollama','label'), 'custom': ()}.get(self.schema,('news',self.schema))

    @property
    def fields(self):
        return fields_for(self, SCHEMA)

PREFS_FILE = ROOT / 'dashboard_preferences.json'
SCHEMA_FILE = ROOT / 'dashboard_schema.json'
SCHEMA = json.loads(SCHEMA_FILE.read_text(encoding='utf-8'))

HINTS = {
    '--db': 'SQLite source archive. Normally keep the existing world-state database.',
    '--data-dir': 'Folder containing world_state.sqlite, HTTP cache and snapshots.',
    '--labels': 'Independent label CSV used as training data; not a prediction CSV.',
    '--model-output': 'Destination for the trained classifier (.joblib). Replaces an existing file at that path.',
    '--model': 'Trusted trained classifier file (.joblib). Never load an untrusted model file.',
    '--news-model': 'Trusted trained classifier file (.joblib) used for news classification.',
    '--output': 'Destination CSV. Existing prediction CSVs at this path may be replaced.',
    '--seed': 'Random seed: use the same seed to reproduce a sample; change it for a different sample.',
    '--count': 'Number of articles to sample. Independently labelled IDs are excluded from predictions.',
    '--company-tickers': 'Comma-separated company tickers for SEC fundamentals and filings.',
    '--price-tickers': 'Comma-separated stock or ETF tickers for price history.',
    '--news-days': 'Number of recent days to search in news RSS.',
    '--skip-sec': 'Do not fetch SEC company facts or filings.',
    '--skip-macro': 'Do not fetch FRED macroeconomic series.',
    '--skip-prices': 'Do not fetch stock or ETF prices.',
    '--verbose': 'Enable detailed debug logging.',
    '--url': 'Ollama server base URL. Usually the local server on port 11434.',
    '--workers': 'Concurrent labelling requests. More workers may increase RAM use and CPU contention.',
    '--timeout': 'Seconds allowed for each Ollama request.',
    '--retries': 'Additional attempts after a failed request; zero disables retries.',
    '--num-predict': 'Maximum generated tokens per response. Increase if responses are truncated.',
    '--context': 'Context window in tokens. Higher values can consume more memory.',
    '--num-thread': 'CPU threads requested per Ollama inference.',
    '--reason': 'true = request and save a short reason; false = label only.',
    '--asof': 'Snapshot cutoff: ISO date/time, e.g. 2026-11-28T00:00:00Z. Blank uses now.',
    '--fred-vintage-date': 'Historical ALFRED vintage date (YYYY-MM-DD); requires FRED_API_KEY.',
}
LABEL_NAMES = {'--db':'Database file', '--data-dir':'Data folder', '--labels':'Training labels CSV', '--model-output':'Save trained classifier to', '--model':'Classifier model file', '--news-model':'News classifier model file', '--output':'Output CSV', '--count':'Article count', '--seed':'Random seed', '--url':'Ollama server URL', '--num-predict':'Maximum output tokens', '--context':'Context window (tokens)', '--num-thread':'CPU threads', '--reason':'Include reasoning', '--timeout':'Timeout (seconds)', '--asof':'Snapshot as-of time', '--from-review':'Sample from event-review queue', '--dry-run':'Dry run (preview only)', '--news-force':'Requery completed windows'}

SKIPS = ('--skip-sec','--skip-macro','--skip-prices')
COLLECT = ('--start','--with-news','--with-documents','--with-exhibits',*SKIPS)
COLLECT_ADV = ('--data-dir','--asof','--company-tickers','--price-tickers','--max-documents','--news-days','--news-backfill','--news-window-days','--news-max-windows','--news-force','--fred-vintage-date','--news-model','--verbose')
COMMANDS = (
    Command('Overview','Data counts','Show database table counts and news class counts.',('--data-count',), basic=('--data-dir',)),
    Command('Overview','Inspect news categories','Browse headlines by category in a native terminal. Press Esc to exit.',('--data-count','inspect'), basic=('--data-dir',),terminal=True),
    Command('Overview','Build world-state JSON','Rebuild the snapshot from stored data; no downloads.',('--state-only',),basic=('--asof',),advanced=('--data-dir','--news-model','--verbose')),
    Command('Collection','Full data refresh','Fetch fundamentals, macro data and prices. Select additional sources or skip sources below.',basic=COLLECT,advanced=COLLECT_ADV),
    Command('Collection','Fetch recent news','Fetch recent news only; skip SEC, macro and price updates.',('--with-news',*SKIPS),basic=('--news-days',),advanced=('--start','--data-dir','--asof','--news-model','--verbose')),
    Command('Collection','Backfill historical news','Fetch dated RSS windows only. Completed windows are skipped unless forced.',('--with-news','--news-backfill',*SKIPS),basic=('--start','--news-window-days','--news-max-windows','--news-force'),advanced=('--data-dir','--asof','--news-model','--verbose')),
    Command('Ollama labelling','Label a random subset','Generate NEW independent labels; preserve existing labels. Select dry run to inspect the sample without calling Ollama.',('ollama','label'),'ollama',('--count','--model','--reason','--dry-run','--from-review'),overrides=(('--count','100'),)),
    Command('Ollama labelling','Label event-review subset','Generate independent labels for NEW articles from the event-review queue.',('ollama','label','--from-review'),'ollama',('--count','--model','--reason','--dry-run'),overrides=(('--count','100'),)),
    Command('Classifier','Compare semantic classifiers','Compare TF-IDF, sentence embeddings and a hybrid on the same frozen historical split. First run downloads a compact CPU encoder. Calibrates on development only; the later test is diagnostic. Saves separate experimental models and reports; no active model changes.',('news','compare-semantic'),'compare-semantic',('--threads','--batch-size')),
    Command('Classifier','Run baseline audit experiment','Run the frozen chronological comparison of original and audited labels. Fits separate models; calibrates on development only, then evaluates the later test. Does not change active model or SQLite.',('news','audit-baseline'),'audit-baseline',('--output-dir',)),
    Command('Classifier','Train on labelled dataset','Fit TF-IDF on independent labels. Select the ChatGPT label CSV explicitly (CLI default may still point to Ollama labels). Blank count uses all labels; all five classes required.',('news','train'),'train',('--labels','--count','--model-output'),warning='Train classifier? The selected model output may be overwritten.'),
    Command('Classifier','Classify a random subset','Classify unseen articles and export a CSV. SQLite is unchanged; independently labelled IDs are excluded.',('news','classify'),'classify',('--count','--output','--model'),overrides=(('--count','500'),)),
    Command('Classifier','Classify entire archive','Classify all eligible articles, update SQLite, rebuild stories and refresh the snapshot.',('news','classify','--all'),'classify',('--output','--model'),warning='Run archive-wide classification? Stored classifications will be updated.'),
    Command('Event pipeline','Screen event candidates','High-recall screening: binary + multiclass + action signals. Exports candidates and full scores; does not update SQLite.',('news','candidates'),'candidates',('--model','--profile','--event-threshold','--binary-threshold','--include-labelled')),
    Command('Event pipeline','Evaluate candidate detector','Weighted recall and precision against reserved audit. Audit headlines must not be in training.',('news','evaluate'),'evaluate',('--model','--profile','--event-threshold','--binary-threshold','--audit')),
    Command('Event pipeline','Export semantic review batch','Blind CSV to upload to ChatGPT; excludes previously reviewed IDs.',('news','review-export'),'review-export',('--count','--candidates','--output')),
    Command('Event pipeline','Review candidates with OpenAI API','Optional cloud review: sends public headlines only. Requires OPENAI_API_KEY and an API model ID; separate billing. Resumes from saved reviews.',('news','review-api'),'review-api',('--api-model','--count','--batch-size','--output'),warning='Run billable OpenAI API review? Public headlines will be sent to OpenAI. Check model and article limit first.'),
    Command('Event pipeline','Import semantic labels','Merge reviewed CSV into persistent review store. Does not verify events or write SQLite.',('news','review-import'),'review-import',('--labels','--output','--replace')),
    Command('Event pipeline','Export targeted training batch','Sample varied event families, uncertainty and non-candidates; excludes benchmark and training headlines.',('news','targeted'),'targeted',('--count','--model','--audit','--output')),
    Command('Event pipeline','Merge training labels','Combine independent training batches into a new dataset. Reject reserved audit leakage and conflicting labels.',('news','merge-labels'),'merge-labels',('--base','--labels','--output')),
    Command('Event pipeline','Export source verification queue','Export semantic events with blank verification fields for evidence review.',('news','verify-export'),'verify-export',('--review','--output')),
    Command('Event pipeline','Build verified event feed','Assemble explicitly verified stories from filled verification CSV; no automatic world-state update.',('news','verify-export'),'verify-export',('--verification','--review','--output'),overrides=(('--output','data/news/predictions/verified_event_feed.csv'),)),
    Command('Event pipeline','Build verified world state','Build snapshot using explicitly verified news only. Legacy headline-only candidates are excluded for this snapshot.',('--state-only',),basic=('--verified-news','--asof','--data-dir'),overrides=(('--verified-news','data/news/predictions/verified_event_feed.csv'),)),
    Command('Maintenance','Reclassify stored news','Rebuild stored classifications, stories and snapshot without downloading news.',('--news-reclassify',),basic=('--news-model','--data-dir'),advanced=('--asof','--verbose'),warning='Reclassify stored news? Existing model classifications will be replaced.'),
    Command('Maintenance','Clear cached events','Clear selected event records and remove the stale snapshot. Raw HTTP cache is retained.',basic=('--clear-events','--data-dir'),overrides=(('--clear-events','news'),),warning='Clear selected cached events? This is destructive.'),
    Command('Advanced','Custom main.py command','For newly added commands or unusual combinations. Enter arguments without python main.py; use Command help for root options.',schema='custom'),
)


# A guided navigation layer over the original command registry. Nothing here
# executes a step automatically; all original commands remain available.
NAVIGATION = (
    ('Model development', ('Train on labelled dataset','Evaluate candidate detector','Screen event candidates','Export targeted training batch','Merge training labels'), True),
    ('Event review and world state', ('Export semantic review batch','Import semantic labels','Export source verification queue','Build verified event feed','Build verified world state'), False),
)
ADVANCED_NAVIGATION = (
    ('Advanced: legacy classifier', ('Classify a random subset', 'Classify entire archive', 'Reclassify stored news', 'Build world-state JSON'), False),
    ('Advanced: automated labelling', ('Label a random subset', 'Label event-review subset', 'Review candidates with OpenAI API'), False),
    ('Advanced: maintenance', ('Clear cached events', 'Custom main.py command'), False),
)
SHORT_NAMES = {
    'Evaluate candidate detector':'Evaluate detector',
    'Screen event candidates':'Screen candidates',
    'Export targeted training batch':'Export training batch',
    'Merge training labels':'Merge returned labels',
    'Train on labelled dataset':'Train classifier',
    'Export semantic review batch':'Export review batch',
    'Import semantic labels':'Import reviewed labels',
    'Export source verification queue':'Export verification queue',
    'Build verified event feed':'Build verified feed',
    'Build verified world state':'Build verified snapshot',
    'Inspect news categories':'Browse news categories',
    'Review candidates with OpenAI API':'Review using OpenAI API',
    'Build world-state JSON':'Build legacy snapshot',
    'Label a random subset':'Ollama: label random sample',
    'Label event-review subset':'Ollama: label review sample',
    'Classify entire archive':'Classify archive (legacy)',
    'Classify a random subset':'Classify sample (legacy)',
    'Reclassify stored news':'Reclassify stored news (legacy)',
    'Custom main.py command':'Custom CLI command',
}
# Only frequent decisions are exposed on the main tab. All remaining options
# continue to be discovered by fields_for and are accessible in More options.
ESSENTIAL = {
    'Evaluate candidate detector': ('--profile',),
    'Screen event candidates': ('--profile','--include-labelled'),
    'Export targeted training batch': ('--count',),
    'Merge training labels': ('--base','--labels','--output'),
    'Train on labelled dataset': ('--labels',),
    'Export semantic review batch': ('--count',),
    'Import semantic labels': ('--labels',),
    'Export source verification queue': (),
    'Build verified event feed': ('--verification',),
    'Build verified world state': ('--verified-news',),
    'Review candidates with OpenAI API': ('--api-model','--count'),
    'Data counts': (), 'Inspect news categories': (),
}
GUIDANCE = {
    'Train on labelled dataset': ('Teach the classifier using an independently labelled CSV. Training data is NOT the benchmark. All labels are used by default.', 'Evaluate the newly trained model. The selected model and dataset are remembered.', 'Evaluate candidate detector'),
    'Evaluate candidate detector': ('Compare the active model against 270 separately ChatGPT-labelled headlines (106 event examples). Weighted event recall and precision measure detection of headline claims, not factual accuracy. This development audit is reused and may share stories with training; it is not a fresh test.', 'Screen the archive with the same model and thresholds. Never train on the audit.', 'Screen event candidates'),
    'Screen event candidates': ('Apply the detector to unseen headlines. Output is a queue of possible events, not confirmed events. This is a read-only operation.', 'Choose: improve the model with more independent labels, or review the candidates if performance is adequate.', 'Export targeted training batch'),
    'Export targeted training batch': ('Select informative unlabelled headlines from the complete screen, including possible events and non-candidates. This creates questions for ChatGPT, NOT training labels.', 'Upload the exported CSV to ChatGPT and save its returned labelled CSV. Next finds a matching returned file automatically; Browse if it is elsewhere.', 'Merge training labels'),
    'Merge training labels': ('Combine the matching returned labelled batch with your current training dataset. A new versioned CSV is written; the old dataset is preserved.', 'Train on the newly merged dataset, then evaluate and screen. This starts the next development round.', 'Train on labelled dataset'),
    'Export semantic review batch': ('Send candidate headlines to ChatGPT for a final semantic label, not for retraining. Previously reviewed IDs are skipped.', 'Save the returned labelled CSV. Next finds it by article IDs and headlines.', 'Import semantic labels'),
    'Import semantic labels': ('Import the matched returned semantic review CSV. This does not establish whether the reported events are true.', 'Export another batch, or proceed to verification when ready. Unreviewed candidates are not verified.', 'Export semantic review batch'),
    'Export source verification queue': ('Export semantic event reports for source checking. No sources are checked automatically.', 'Check evidence and complete the exported verification CSV before building a feed. See README_event_pipeline.txt.', 'Build verified event feed'),
    'Build verified event feed': ('Consolidate explicitly verified events from a completed verification CSV, removing duplicate stories.', 'Build the verified snapshot from the generated feed.', 'Build verified world state'),
    'Build verified world state': ('Build the world-state JSON using verified news and stored financial data.', 'When ready for a new cycle, evaluate the model and screen again.', 'Evaluate candidate detector'),
}
# Explicit training input prevents accidentally falling back to old Ollama labels.
COMMANDS = tuple(replace(c, basic=ESSENTIAL.get(c.name,c.basic),
    advanced=tuple(dict.fromkeys((*c.basic,*c.advanced))) if c.name in ESSENTIAL else c.advanced,
    overrides=(*c.overrides, ('--profile','focused')) if c.schema in ('candidates','evaluate') else
              (*c.overrides, ('--labels','data/news/datasets/news_chatgpt_500_labelled.csv')) if c.schema=='train' else
              (*c.overrides, ('--verification','data/news/predictions/verification_queue.csv')) if c.name=='Build verified event feed' else c.overrides)
    for c in COMMANDS)
# Avoid a duplicated option appearing on both tabs; basic membership wins.
BY_NAME = {c.name:c for c in COMMANDS}
INDEX = {c.name:i for i,c in enumerate(COMMANDS)}

PALETTES = {
    False: dict(root='#edf1f5', surface='#ffffff', text='#17283a', muted='#526479', input='#ffffff',
                line='#ccd5df', hover='#e7eef4', disabled='#e3e9ef', accent='#176b65', accent_hover='#10534e',
                nav='#f8fafc', selected='#d7eeea', selected_text='#124c47', header='#ffffff', log='#f7f9fc', log_text='#23374a', tip='#24384a', tip_text='#ffffff'),
    True: dict(root='#101720', surface='#18232e', text='#e4edf5', muted='#9eb0c1', input='#111b25',
               line='#354454', hover='#263747', disabled='#26313c', accent='#287e75', accent_hover='#31958a',
               nav='#141f2a', selected='#24534e', selected_text='#e5f9f5', header='#18232e', log='#101923', log_text='#dbe7f2', tip='#dce8f1', tip_text='#17283a'),
}


def load_dark_mode():
    try:
        return json.loads(PREFS_FILE.read_text(encoding='utf-8')).get('dark_mode') is True
    except (OSError, ValueError, AttributeError):
        return False


class Tooltip:
    """Delayed pointer-only hover help; explicit click/keyboard activation also works."""
    def __init__(self, widget, text, palette):
        self.widget, self.text, self.palette = widget, text, palette
        self.pending = self.popup = None
        widget.bind('<Enter>', self.schedule, add='+')
        widget.bind('<Leave>', self.hide, add='+')
        widget.bind('<FocusOut>', self.hide, add='+')
        widget.bind('<Button-1>', self.show, add='+')
        widget.bind('<Return>', self.show, add='+')
        widget.bind('<space>', self.show, add='+')
        widget.bind('<Escape>', self.hide, add='+')
        widget.bind('<Unmap>', self.hide, add='+')
        widget.bind('<Destroy>', self.hide, add='+')

    def schedule(self, _event=None):
        self.hide()
        self.pending = self.widget.after(300, self.show_if_hovered)

    def show_if_hovered(self):
        self.pending = None
        try:
            if not self.widget.winfo_exists() or not self.widget.winfo_viewable():
                return
            x, y = self.widget.winfo_pointerxy()
            if self.widget.winfo_containing(x, y) != self.widget:
                return
        except tk.TclError:
            return
        self.show()

    def show(self, _event=None):
        self.hide()
        if not self.widget.winfo_exists() or not self.widget.winfo_viewable(): return
        text = self.text() if callable(self.text) else self.text
        p = self.palette()
        popup = self.popup = tk.Toplevel(self.widget)
        popup.withdraw()
        popup.wm_overrideredirect(True)
        popup.attributes('-topmost', True)
        label = tk.Label(popup, text=text, bg=p['tip'], fg=p['tip_text'], justify='left',
                         wraplength=390, padx=12, pady=8, font=('Segoe UI',10))
        label.pack()
        popup.update_idletasks()
        x = self.widget.winfo_rootx() + self.widget.winfo_width() + 6
        y = self.widget.winfo_rooty()
        x = max(0,min(x,self.widget.winfo_screenwidth()-popup.winfo_reqwidth()-8))
        y = max(0,min(y,self.widget.winfo_screenheight()-popup.winfo_reqheight()-8))
        popup.geometry(f'+{x}+{y}')
        popup.deiconify()

    def hide(self, _event=None):
        if self.pending is not None:
            try: self.widget.after_cancel(self.pending)
            except tk.TclError: pass
            self.pending = None
        if self.popup is not None:
            try: self.popup.destroy()
            except tk.TclError: pass
            self.popup = None


def fields_for(command, schema):
    if command.schema == 'custom':
        return ()
    rows = {r['flag']:r for r in schema[command.schema]}
    flags = list(command.basic) + list(command.advanced)
    if command.schema != 'world' or command.name == 'Full data refresh':
        # Newly added collection/training options appear under More options.
        # Keep mutually unrelated world-state operations in their own presets.
        excluded = {'--clear-events','--data-count','--state-only','--news-reclassify'} if command.schema=='world' else set()
        flags += [f for f in rows if f not in flags and f not in excluded]
    fixed = set(command.args)
    overrides = dict(command.overrides)
    fields = []
    for flag in dict.fromkeys(flags):
        if (command.name == 'Export source verification queue' and flag == '--verification') or flag in fixed or flag not in rows or (command.schema == 'classify' and flag == '--all') or (command.schema == 'classify' and '--all' in fixed and flag == '--count'):
            continue
        r = rows[flag]
        if r['kind'] == 'unsupported':
            continue
        kind = r['kind']
        label = LABEL_NAMES.get(flag,flag[2:].replace('-',' ').capitalize())
        hint = r['help'] or HINTS.get(flag,'Set this option to override the project default.')
        if flag in ('--data-dir','--output-dir'): kind = 'dir'
        if flag == '--model' and command.schema == 'ollama':
            kind = 'ollama'; label = 'Ollama model'; hint = 'Choose an installed model, or type its exact Ollama tag. Refresh reads the configured server; it does not download models.'
        if flag == '--output' and command.schema == 'ollama':
            hint = 'Independent label CSV; existing valid labels are retained and new labels appended.'
        if flag == '--labels' and command.schema in ('review-import','merge-labels'):
            label = 'Returned labelled CSV'; hint = 'Select the independently labelled CSV returned by ChatGPT, not the unlabelled export.'
        if flag == '--base':
            label = 'Current training dataset'; hint = 'Existing independent training labels. For later rounds choose the latest merged dataset; do not choose the reserved audit.'
        if flag == '--count' and command.schema == 'train':
            hint = 'Train on a random subset of independent labels. Leave blank to use all.'
        if flag == '--count' and command.schema == 'classify':
            hint = HINTS[flag]
        default = overrides.get(flag, False if kind == 'bool' else '')
        required = r['required'] or flag in overrides and flag in ('--clear-events','--count') or (command.name=='Build verified event feed' and flag=='--verification') or (command.name=='Build verified world state' and flag=='--verified-news') or (command.schema=='train' and flag=='--labels')
        pd = r['default']
        if flag == '--output' and command.schema == 'classify' and pd is None:
            pd = 'data/news/predictions/' + ('archive_predictions.csv' if '--all' in fixed else 'random_sample_predictions.csv')
        fields.append(Field(label,flag,default,kind,tuple(r['choices']),required,hint,pd,flag not in command.basic))
    return tuple(fields)


def split_args(value: str) -> list[str]:
    """Use the native Windows command-line parser; retain paths and quoted titles."""
    if not value.strip():
        return []
    if os.name != 'nt':
        return shlex.split(value)
    from ctypes import wintypes
    parser = ctypes.windll.shell32.CommandLineToArgvW
    parser.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)]
    parser.restype = ctypes.POINTER(wintypes.LPWSTR)
    free = ctypes.windll.kernel32.LocalFree
    free.argtypes = [ctypes.c_void_p]
    free.restype = ctypes.c_void_p
    argc = ctypes.c_int()
    argv = parser('dashboard ' + value, ctypes.byref(argc))
    if not argv:
        raise ValueError('Could not parse arguments.')
    try:
        return [argv[i] for i in range(1, argc.value)]
    finally:
        free(ctypes.cast(argv, ctypes.c_void_p))


def build_args(command: Command, values: list[str | bool], extra: str = '') -> list[str]:
    args = list(command.args)
    for field, value in zip(command.fields, values):
        if field.kind == 'bool':
            if value: args.append(field.flag)
            continue
        value = str(value).strip()
        if not value:
            if field.required: raise ValueError(f'{field.label} is required.')
            continue
        if field.choices and value not in field.choices:
            raise ValueError(f'{field.label}: choose one of {", ".join(field.choices)}.')
        if field.kind in ('int','float'):
            try:
                number = int(value) if field.kind == 'int' else float(value)
                if not math.isfinite(number): raise ValueError
                if field.flag == '--retries' and number < 0: raise ValueError
                if field.flag in ('--event-threshold','--binary-threshold'):
                    if not 0 <= number <= 1: raise ValueError
                elif field.flag not in ('--seed','--retries') and number <= 0: raise ValueError
            except ValueError:
                raise ValueError(f'{field.label}: enter a valid {"integer" if field.kind == "int" else "number"}'+(' (zero or greater).' if field.flag == '--retries' else '.' if field.flag == '--seed' else ' greater than zero.')) from None
        if field.flag in ('--start','--fred-vintage-date'):
            try: date.fromisoformat(value)
            except ValueError: raise ValueError(f'{field.label}: use YYYY-MM-DD.') from None
        if field.flag == '--asof':
            try: datetime.fromisoformat(value.replace('Z','+00:00'))
            except ValueError: raise ValueError('Snapshot as-of time: use ISO date/time.') from None
        args.extend((field.flag, value))
    if command.schema == 'custom':
        args.extend(split_args(extra))
        if not args: raise ValueError('Enter main.py arguments, or select a workflow.')
    return args


def display_cmd(args: list[str]) -> str:
    cmd = ['python', 'main.py', *args]
    return subprocess.list2cmdline(cmd) if os.name == 'nt' else shlex.join(cmd)


class Dashboard:
    def __init__(self, window: tk.Tk):
        self.window = window
        self.proc: subprocess.Popen | None = None
        self.native: subprocess.Popen | None = None
        self.busy = False
        self.stopping = False
        self.events: queue.Queue = queue.Queue()
        self.history = {}
        self.active_fields = ()
        self.model_widget = None
        self.model_status = None
        self.model_request = 0
        self.schema_status = tk.StringVar(value='Options: bundled NVDA schema (checking local CLI…)')
        self.current: Command | None = None
        self.fields: list[tk.Variable] = []
        self.extra = tk.StringVar()
        self.in_terminal = tk.BooleanVar()
        self.status = tk.StringVar(value='Ready')
        self.preview = tk.StringVar()
        self.heading = tk.StringVar()
        self.description = tk.StringVar()
        self.window.title('Crystal Ball | NVDA command centre')
        self.window.geometry('1160x790')
        self.window.minsize(900, 650)
        self.dark_mode = tk.BooleanVar(value=load_dark_mode())
        self.workflow=Workflow(ROOT)
        self.mode=tk.StringVar(value=self.workflow.get('mode','workflow'))
        self.form_mode=self.mode.get()
        self.running_context=None
        self.done_steps=self.workflow.get('done_steps',{})
        self.last_guided=self.workflow.get('step','Evaluate candidate detector')
        self.details_visible = tk.BooleanVar(value=False)
        self.next_note = tk.StringVar()
        self.file_note = tk.StringVar()
        self.nav_groups = {}
        self.setup_style()
        self.build_ui()
        self.extra.trace_add('write', self.update_preview)
        self.in_terminal.trace_add('write', self.update_preview)
        self.navigate(self.last_guided if self.mode.get()=='workflow' else self.workflow.get('command','Data counts'))
        self.window.after(60, self.poll)
        self.window.after(100, self.refresh_schema)
        self.window.protocol('WM_DELETE_WINDOW', self.close)
        self.window.bind('<Configure>',self.on_resize,add='+')
        if not MAIN.is_file():
            self.status.set('main.py not found — move dashboard.py into the NVDA folder')
            self.append('Place this dashboard beside the project main.py.\n')

    @property
    def palette(self):
        return PALETTES[self.dark_mode.get()]

    def setup_style(self):
        p = self.palette
        s = ttk.Style(self.window)
        s.theme_use('clam')
        self.window.configure(bg=p['root'])
        s.configure('.', font=('Segoe UI',10), foreground=p['text'], background=p['surface'],
                    fieldbackground=p['input'], bordercolor=p['line'], lightcolor=p['line'], darkcolor=p['line'],
                    troughcolor=p['root'], arrowcolor=p['muted'], selectbackground=p['selected'], selectforeground=p['selected_text'])
        s.configure('TFrame', background=p['surface'])
        s.configure('Shell.TFrame', background=p['root'])
        s.configure('Nav.TFrame', background=p['nav'])
        s.configure('TLabel', background=p['surface'], foreground=p['text'])
        s.configure('Nav.TLabel', background=p['nav'], foreground=p['muted'])
        s.configure('Footer.TLabel', background=p['root'], foreground=p['muted'])
        s.configure('Status.TLabel', background=p['root'], foreground=p['accent'] if not self.dark_mode.get() else '#81d1bd', font=('Segoe UI',10,'bold'))
        s.configure('TButton', padding=(9,5), width=0, background=p['surface'], foreground=p['text'])
        s.map('TButton', background=[('disabled',p['disabled']),('active',p['hover'])], foreground=[('disabled',p['muted'])])
        s.configure('Primary.TButton', background=p['accent'], foreground='#ffffff', font=('Segoe UI',10,'bold'))
        s.map('Primary.TButton', background=[('disabled',p['disabled']),('active',p['accent_hover'])], foreground=[('disabled',p['muted'])])
        s.configure('Help.TButton', padding=(2,0), font=('Segoe UI',9,'bold'), foreground=p['muted'], background=p['surface'], borderwidth=0)
        s.map('Help.TButton', background=[('active',p['hover'])])
        s.configure('Title.TLabel', font=('Segoe UI',20,'bold'))
        s.configure('Muted.TLabel', foreground=p['muted'])
        s.configure('TEntry', foreground=p['text'], fieldbackground=p['input'], insertcolor=p['text'], padding=4)
        s.map('TEntry', fieldbackground=[('readonly',p['input']),('disabled',p['disabled'])], foreground=[('disabled',p['muted'])])
        s.configure('TCombobox', foreground=p['text'], fieldbackground=p['input'], background=p['surface'], insertcolor=p['text'], padding=4)
        s.map('TCombobox', fieldbackground=[('readonly',p['input']),('disabled',p['disabled'])], foreground=[('readonly',p['text']),('disabled',p['muted'])], background=[('active',p['hover'])])
        for pattern,color in (('background',p['input']),('foreground',p['text']),('selectBackground',p['selected']),('selectForeground',p['selected_text'])):
            self.window.option_add('*TCombobox*Listbox.'+pattern,color)
        s.configure('TCheckbutton', background=p['surface'], foreground=p['text'], indicatorbackground=p['input'], indicatorforeground=p['text'])
        s.map('TCheckbutton', background=[('active',p['hover'])], indicatorbackground=[('selected',p['accent']),('!selected',p['input'])], indicatorforeground=[('selected','#ffffff')])
        s.configure('Nav.TCheckbutton', background=p['nav'])
        s.configure('Footer.TCheckbutton', background=p['root'])
        s.configure('TNotebook', background=p['surface'], bordercolor=p['line'], tabmargins=(0,0,0,0))
        s.configure('TNotebook.Tab', padding=(12,6), background=p['root'], foreground=p['muted'])
        s.map('TNotebook.Tab', background=[('selected',p['surface']),('active',p['hover'])], foreground=[('selected',p['text'])])
        s.configure('Treeview', background=p['nav'], fieldbackground=p['nav'], foreground=p['text'], rowheight=30, borderwidth=0, font=('Segoe UI',10))
        s.map('Treeview', background=[('selected',p['selected'])], foreground=[('selected',p['selected_text'])])
        s.configure('TPanedwindow', background=p['root'])
        s.configure('TScrollbar', background=p['disabled'], troughcolor=p['root'], arrowcolor=p['muted'])
        s.map('TScrollbar', background=[('active',p['hover'])])
        if hasattr(self,'tree'):
            self.tree.tag_configure('group',foreground=p['muted'])
            for _, canvas in self.forms: canvas.configure(background=p['surface'])
            self.log.configure(bg=p['log'],fg=p['log_text'],insertbackground=p['text'],selectbackground=p['selected'],selectforeground=p['selected_text'])

    def change_theme(self):
        self.setup_style()
        try:
            temp = PREFS_FILE.with_suffix('.tmp')
            temp.write_text(json.dumps({'dark_mode':self.dark_mode.get()},indent=2), encoding='utf-8')
            temp.replace(PREFS_FILE)
        except OSError as e:
            self.append(f'Could not save theme preference: {e}\n')

    def help_icon(self, parent, hint):
        icon = ttk.Button(parent,text='?',width=2,style='Help.TButton',takefocus=True)
        Tooltip(icon,hint,lambda:self.palette)
        return icon

    def rebuild_navigation(self):
        opened = {name:bool(self.tree.item(iid,'open')) for name,iid in self.nav_groups.items() if self.tree.exists(iid)}
        self.tree.delete(*self.tree.get_children())
        self.nav_groups = {}
        rows = NAVIGATION if self.mode.get()=='workflow' else tuple((g,tuple(c.name for c in COMMANDS if c.group==g),g=='Overview') for g in dict.fromkeys(c.group for c in COMMANDS))
        for group,names,default_open in rows:
            parent = self.tree.insert('','end',text=group,open=opened.get(group,default_open),tags=('group',))
            self.nav_groups[group] = parent
            for name in names:
                self.tree.insert(parent,'end',iid=f'cmd{INDEX[name]}',text=(SHORT_NAMES.get(name,name) if self.mode.get()=='workflow' else name))
        if self.current:
            iid = f'cmd{INDEX[self.current.name]}'
            if self.tree.exists(iid):
                self.tree.selection_set(iid)
                self.tree.see(iid)
            else: self.tree.selection_remove(*self.tree.selection())

    def navigate(self,name):
        iid = f'cmd{INDEX[name]}'
        if not self.tree.exists(iid):
            return
        self.tree.selection_set(iid)
        self.tree.focus(iid)
        self.tree.see(iid)
        if self.current is not BY_NAME[name]: self.select(BY_NAME[name])
        self.persist_selection(name)

    def toggle_details(self):
        if self.details_visible.get():
            self.details.pack(fill='x',pady=(4,0),before=self.actions)
        else:
            self.details.pack_forget()
        self.resize_options()

    def build_ui(self):
        header = ttk.Frame(self.window,padding=(20,12)); header.pack(fill='x')
        ttk.Label(header,text='CRYSTAL BALL  /  NVDA',font=('Segoe UI',16,'bold')).pack(side='left')
        ttk.Label(header,text='Command centre',style='Muted.TLabel').pack(side='right')
        footer = ttk.Frame(self.window,style='Shell.TFrame',padding=(15,6)); footer.pack(side='bottom',fill='x')
        ttk.Label(footer,textvariable=self.status,style='Status.TLabel').pack(side='left')
        ttk.Checkbutton(footer,text='Dark mode',variable=self.dark_mode,command=self.change_theme,style='Footer.TCheckbutton').pack(side='right')
        ttk.Label(footer,text=f'Python {sys.version_info.major}.{sys.version_info.minor}  |  {ROOT.name}',style='Footer.TLabel').pack(side='right',padx=12)
        body = ttk.Panedwindow(self.window, orient='horizontal'); body.pack(fill='both',expand=True,padx=12,pady=8)
        nav = ttk.Frame(body,style='Nav.TFrame',width=295,padding=(5,8)); body.add(nav,weight=0)
        ttk.Label(nav,text='VIEW',style='Nav.TLabel',font=('Segoe UI',10,'bold')).pack(anchor='w',padx=8,pady=(0,4))
        views=ttk.Frame(nav,style='Nav.TFrame'); views.pack(fill='x',padx=8,pady=(0,8))
        for label,value in [('Workflow','workflow'),('Commands','commands')]:
            ttk.Radiobutton(views,text=label,value=value,variable=self.mode,command=self.change_view).pack(side='left',padx=(0,6))
        self.nav_hint=tk.StringVar(value='Train → evaluate → screen → decide' if self.mode.get()=='workflow' else 'All commands, grouped by purpose.')
        ttk.Label(nav,textvariable=self.nav_hint,style='Nav.TLabel',wraplength=255,justify='left').pack(anchor='w',padx=8,pady=(0,8))
        nav_list = ttk.Frame(nav,style='Nav.TFrame'); nav_list.pack(fill='both',expand=True)
        self.tree = ttk.Treeview(nav_list,show='tree',selectmode='browse')
        tree_scroll = ttk.Scrollbar(nav_list,orient='vertical',command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)
        tree_scroll.pack(side='right',fill='y'); self.tree.pack(side='left',fill='both',expand=True)
        self.tree.column('#0',width=272,minwidth=220,stretch=True)
        self.tree.tag_configure('group',foreground=self.palette['muted'],font=('Segoe UI',10,'bold'))
        self.rebuild_navigation()
        self.tree.bind('<<TreeviewSelect>>',self.on_tree)
        ttk.Button(nav,text='Open datasets',command=lambda:self.open_folder(self.workflow.datasets)).pack(fill='x',padx=8,pady=(8,2))
        ttk.Button(nav,text='Open NVDA folder',command=self.open_folder).pack(fill='x',padx=8,pady=4)

        right = ttk.Frame(body,style='Shell.TFrame'); body.add(right,weight=1)
        top = ttk.Frame(right,padding=(14,12)); top.pack(fill='x',pady=(0,6))
        ttk.Label(top,textvariable=self.heading,style='Title.TLabel').pack(anchor='w')
        desc = ttk.Label(top,textvariable=self.description,style='Muted.TLabel',wraplength=650,justify='left')
        desc.pack(anchor='w',fill='x',pady=(3,8))
        self.tabs = ttk.Notebook(top); self.tabs.pack(fill='both',expand=True)
        self.forms=[]
        for tab_name in ('Options','More options'):
            outer=ttk.Frame(self.tabs); self.tabs.add(outer,text=tab_name)
            canvas=tk.Canvas(outer,height=156,background=self.palette['surface'],highlightthickness=0)
            scroll=ttk.Scrollbar(outer,orient='vertical',command=canvas.yview)
            canvas.configure(yscrollcommand=scroll.set)
            scroll.pack(side='right',fill='y'); canvas.pack(side='left',fill='both',expand=True)
            form=ttk.Frame(canvas,padding=(8,7))
            item=canvas.create_window((0,0),window=form,anchor='nw')
            form.bind('<Configure>',lambda e,c=canvas:c.configure(scrollregion=c.bbox('all')))
            canvas.bind('<Configure>',lambda e,c=canvas,i=item:c.itemconfigure(i,width=e.width))
            self.forms.append((form,canvas))
        self.tabs.bind('<<NotebookTabChanged>>',self.resize_options)
        self.window.bind_all('<MouseWheel>',self.scroll_options,add='+')
        self.window.bind_all('<Button-4>',self.scroll_options,add='+')
        self.window.bind_all('<Button-5>',self.scroll_options,add='+')
        self.custom_frame=ttk.Frame(top)
        custom_head=ttk.Frame(self.custom_frame); custom_head.pack(fill='x')
        ttk.Label(custom_head,text='Custom main.py arguments').pack(side='left')
        self.help_icon(custom_head,'Enter arguments only, without python main.py. Use Command help to inspect available options.').pack(side='left')
        ttk.Entry(self.custom_frame,textvariable=self.extra).pack(fill='x')
        ttk.Label(top,text='Hover over ? for help and defaults. Blank optional fields use project defaults.',style='Muted.TLabel',font=('Segoe UI',9)).pack(anchor='w',pady=(4,0))
        details_bar=ttk.Frame(top); details_bar.pack(fill='x',pady=(4,0))
        ttk.Checkbutton(details_bar,text='Command details',variable=self.details_visible,command=self.toggle_details).pack(side='left')
        self.details=ttk.Frame(top)
        ttk.Entry(self.details,textvariable=self.preview,state='readonly',font=('Consolas',10)).pack(fill='x',pady=(0,4))
        options_bar=ttk.Frame(self.details); options_bar.pack(fill='x')
        ttk.Label(options_bar,textvariable=self.schema_status,style='Muted.TLabel',wraplength=430).pack(side='left',fill='x',expand=True)
        self.refresh_btn=ttk.Button(options_bar,text='Refresh options',command=self.refresh_schema); self.refresh_btn.pack(side='right')
        terminal_bar=ttk.Frame(self.details); terminal_bar.pack(fill='x')
        ttk.Checkbutton(terminal_bar,text='Open in native terminal',variable=self.in_terminal).pack(side='left')
        self.help_icon(terminal_bar,'Use a separate Windows console for interactive commands. The category inspector always uses it.').pack(side='left')
        self.help_btn=ttk.Button(terminal_bar,text='Command help',command=self.show_help); self.help_btn.pack(side='right')
        ttk.Button(terminal_bar,text='Copy command',command=self.copy_command).pack(side='right',padx=5)
        self.actions=ttk.Frame(top); self.actions.pack(fill='x',pady=(8,0))
        self.run_btn=ttk.Button(self.actions,text='Run',style='Primary.TButton',command=self.run_selected); self.run_btn.pack(side='left')
        self.stop_btn=ttk.Button(self.actions,text='Stop',command=self.stop,state='disabled'); self.stop_btn.pack(side='left',padx=6)
        self.next_btn=ttk.Button(self.actions,text='Next step',command=self.go_next); self.next_btn.pack(side='right')
        self.alt_btn=ttk.Button(self.actions,text='Review candidates',command=self.go_alternate)
        self.files_btn=ttk.Button(self.actions,text='Open batch folder',command=self.open_batch_folder)
        self.next_label=ttk.Label(top,textvariable=self.next_note,style='Muted.TLabel',wraplength=650,justify='left')
        self.next_label.pack(anchor='w',fill='x',pady=(7,0))
        self.file_label=ttk.Label(top,textvariable=self.file_note,style='Muted.TLabel',wraplength=650,justify='left'); self.file_label.pack(anchor='w',fill='x',pady=(2,0))
        top.bind('<Configure>',lambda e:(desc.configure(wraplength=max(260,e.width-32)),self.next_label.configure(wraplength=max(260,e.width-32)),self.file_label.configure(wraplength=max(260,e.width-32))))
        output=ttk.Frame(right,padding=10); output.pack(fill='both',expand=True)
        out_head=ttk.Frame(output); out_head.pack(fill='x',pady=(0,5))
        ttk.Label(out_head,text='OUTPUT',font=('Segoe UI',10,'bold')).pack(side='left')
        ttk.Button(out_head,text='Clear',command=self.clear_log).pack(side='right')
        ttk.Button(out_head,text='Save log',command=self.save_log).pack(side='right',padx=5)
        ttk.Button(out_head,text='Open results',command=self.open_results).pack(side='right')
        log_frame=ttk.Frame(output); log_frame.pack(fill='both',expand=True)
        p=self.palette
        self.log=tk.Text(log_frame,bg=p['log'],fg=p['log_text'],insertbackground=p['text'],selectbackground=p['selected'],selectforeground=p['selected_text'],font=('Consolas',10),wrap='word',relief='flat',padx=10,pady=8,height=9,state='disabled')
        yscroll=ttk.Scrollbar(log_frame,orient='vertical',command=self.log.yview)
        self.log.configure(yscrollcommand=yscroll.set); yscroll.pack(side='right',fill='y'); self.log.pack(side='left',fill='both',expand=True)

    def persist_selection(self,name):
        if self.mode.get()=='workflow': self.last_guided=name; self.workflow.set(step=name)
        else: self.workflow.set(command=name)

    def change_view(self):
        if self.busy:
            self.mode.set(self.workflow.get('mode','workflow')); return
        self.workflow.set(mode=self.mode.get())
        self.nav_hint.set('Train → evaluate → screen → decide' if self.mode.get()=='workflow' else 'All commands, grouped by purpose.')
        self.rebuild_navigation()
        target=self.last_guided if self.mode.get()=='workflow' else self.workflow.get('command','Data counts')
        self.navigate(target)
        if self.form_mode!=self.mode.get(): self.select(BY_NAME[target])

    def go_next(self):
        guide=GUIDANCE.get(self.current.name)
        if guide and self.step_complete(): self.navigate(guide[2])

    def go_alternate(self):
        if not self.step_complete(): return
        if self.current.schema=='candidates':
            if not self.effective('--include-labelled') and not messagebox.askyesno('Review scope','This queue covers unseen articles only. Previously labelled articles are excluded. Continue with this queue? For full historical review, enable Include labelled in Screen candidates and run again.',parent=self.window): return
            self.navigate('Export semantic review batch')
        else:
            if not messagebox.askyesno('Finish semantic review?','Only reviewed event headlines will enter verification. If there are more candidates you want reviewed, choose Next to export another batch instead.',parent=self.window): return
            self.navigate('Export source verification queue')

    def open_batch_folder(self):
        kind='training' if self.current.schema=='targeted' else 'review'
        path=self.workflow.get(kind+'_batch')
        self.open_folder((ROOT/path).parent if path else self.workflow.pred)

    def effective(self, flag):
        for f,v in zip(self.active_fields,self.fields):
            if f.flag==flag:
                raw=v.get()
                if f.kind=='bool': return bool(raw)
                val=raw or f.project_default
                return None if val is None else str(val)
        return None

    def step_complete(self):
        if not self.current: return False
        rec=self.done_steps.get(self.current.name)
        if not rec: return False
        try: return rec.get('effective')=={f.flag:self.effective(f.flag) for f in self.active_fields} and all((stamp(ROOT/p) is not None if self.current.name=='Export source verification queue' else stamp(ROOT/p)==sig) for p,sig in rec['files'].items())
        except (ValueError,KeyError,TypeError): return False

    def update_next(self):
        if not hasattr(self,'next_btn') or not self.current: return
        guided=self.mode.get()=='workflow' and self.current.name in GUIDANCE
        for b in (self.next_btn,self.alt_btn,self.files_btn): b.pack_forget()
        if not guided: self.file_note.set(''); return
        k=self.current.schema; w=self.workflow
        batch=w.get(('training' if k in ('targeted','merge-labels') else 'review')+'_batch') if k in ('targeted','merge-labels','review-export','review-import') else None
        if batch: self.file_note.set('Latest exported batch: '+Path(batch).name)
        elif k in ('evaluate','candidates'): self.file_note.set(('Benchmark: '+Path(self.effective('--audit') or 'nvda_270_headline_validation_audit.csv').name+' (never train on this)') if k=='evaluate' else 'Outputs: event_candidates.csv and candidate_screen.csv (or your chosen paths)')
        else: self.file_note.set('')
        guide=GUIDANCE[self.current.name]
        ready=self.step_complete() and not self.busy
        self.next_btn.configure(text='Improve model' if self.current.schema=='candidates' else 'Next: '+SHORT_NAMES.get(guide[2],guide[2]),state='normal' if ready else 'disabled')
        self.next_btn.pack(side='right')
        if self.current.schema in ('candidates','review-import'):
            self.alt_btn.configure(text='Review candidates' if self.current.schema=='candidates' else 'Proceed to verification',state='normal' if ready else 'disabled'); self.alt_btn.pack(side='right',padx=5)
        if self.current.schema in ('targeted','review-export'):
            self.files_btn.pack(side='right',padx=5)

    def guided_values(self,command):
        w=self.workflow; k=command.schema; vals={}
        if k=='train': vals['--labels']=w.training()
        if k=='merge-labels':
            vals['--base']=w.training(); vals['--labels']=w.returned('training')
            vals['--output']=w.get('merge_output') or w.unique(w.datasets,'news_training_merged')
            w.set(merge_output=vals['--output'])
        if k=='review-import': vals['--labels']=w.returned('review')
        if k in ('targeted','review-export'):
            kind='training' if k=='targeted' else 'review'
            vals['--output']=w.get(kind+'_batch') or w.unique(w.pred,kind+'_input')
        if k in ('evaluate','candidates','targeted','train'):
            if w.get('model'): vals['--model-output' if k=='train' else '--model']=w.get('model')
        if k in ('evaluate','candidates'):
            vals.update(w.get('screen_settings',{}))
        if k in ('train','merge-labels','review-import','verify-export') and w.get('screen_settings',{}).get('--db'): vals['--db']=w.get('screen_settings',{})['--db']
        if k=='targeted' and w.get('screen'): vals['--screen']=w.get('screen')
        if k in ('review-export','review-import') and w.get('candidates'): vals['--candidates']=w.get('candidates')
        if k=='review-export' and w.get('review_store'): vals['--existing']=w.get('review_store')
        if k=='review-import' and w.get('review_store'): vals['--output']=w.get('review_store')
        if k=='verify-export' and w.get('review_store'): vals['--review']=w.get('review_store')
        if command.name=='Export source verification queue': vals['--output']=w.get('verification') or w.unique(w.pred,'verification_queue')
        if command.name=='Build verified event feed' and w.get('verification'): vals['--verification']=w.get('verification')
        if command.name=='Build verified world state' and w.get('verified_feed'): vals['--verified-news']=w.get('verified_feed')
        # Resume successful command arguments exactly across sessions. New linked inputs override them.
        return vals

    def on_tree(self, _event=None):
        selected = self.tree.selection()
        if selected and selected[0].startswith('cmd'):
            c = COMMANDS[int(selected[0][3:])]
            if c is not self.current:
                if self.busy:
                    self.tree.selection_set(f'cmd{INDEX[self.current.name]}'); return
                self.select(c)
                self.persist_selection(c.name)

    def select(self, command):
        if self.current:
            self.history[(self.form_mode,self.current.name)] = ({f.flag:v.get() for f,v in zip(self.active_fields,self.fields)}, self.extra.get(), self.in_terminal.get())
        self.current = command
        self.form_mode=self.mode.get()
        old = self.history.get((self.mode.get(),command.name))
        self.heading.set(command.name)
        guide=GUIDANCE.get(command.name) if self.mode.get()=='workflow' else None
        guided=self.guided_values(command) if guide else ({'--labels':self.workflow.training()} if command.schema=='train' and not old else {'--base':self.workflow.training()} if command.schema=='merge-labels' and not old else {})
        rec=self.done_steps.get(command.name,{})
        if guide and not old and self.workflow.get('step')==command.name and rec.get('effective') and all(stamp(ROOT/p)==sig for p,sig in rec.get('files',{}).items()):
            guided.update({f.flag:rec['effective'][f.flag] for f in command.fields if f.flag in rec['effective'] and rec['effective'][f.flag] is not None})
        self.description.set(guide[0] if guide else command.description)
        self.next_note.set(guide[1] if guide else '')
        if guide:
            self.next_btn.configure(text='Next: '+SHORT_NAMES.get(guide[2],guide[2]))
            self.next_btn.pack(side='right')
        else: self.next_btn.pack_forget()
        self.run_btn.configure(text='Run '+{'evaluate':'evaluation','candidates':'screening','train':'training','review-export':'export','review-import':'import','targeted':'export','merge-labels':'merge','review-api':'API review','verify-export':'verification step'}.get(command.schema,'command'))
        self.model_request += 1
        self.model_widget = self.model_status = None
        self.fields = []
        self.active_fields = command.fields
        for form,canvas in self.forms:
            for child in form.winfo_children(): child.destroy()
            canvas.yview_moveto(0)
        self.tabs.select(0)
        self.custom_frame.pack_forget()
        if command.schema == 'custom':
            self.custom_frame.pack(fill='x',pady=5,before=self.tabs)
        self.extra.set(old[1] if old else '')
        self.in_terminal.set(old[2] if old else command.terminal)
        for f in self.active_fields:
            form,canvas = self.forms[int(f.advanced)]
            value = guided.get(f.flag,old[0].get(f.flag,f.default) if old else f.default)
            if guide and command.schema in ('targeted','review-export') and f.flag=='--output': value=guided[f.flag]
            cell = ttk.Frame(form); cell.pack(fill='x',pady=(0,6))
            default = f.project_default
            default_text = ('Off' if default is False else 'On' if default is True else 'not set / automatic' if default is None else str(default))
            hint = f'{f.help}\n\nArgument: {f.flag}\n' + (f'Required; suggested: {f.default}.' if f.required and f.default else 'Required.' if f.required else f'Project default: {default_text}.')
            if f.kind != 'bool' and not f.required: hint += ' Blank = default.'
            if f.choices: hint += '\nChoices: '+', '.join(f.choices)
            if f.flag=='--profile': hint += '\nFocused: smaller candidate queue. Broad: more coverage, more review.'
            if f.flag=='--include-labelled': hint += '\nEnable for full historical review including training articles; leave off to reproduce the unseen-archive benchmark.'
            if f.kind == 'bool':
                var = tk.BooleanVar(value=value)
                ttk.Checkbutton(cell,text=f.label,variable=var).pack(side='left')
                self.help_icon(cell,hint).pack(side='left',padx=(3,0))
            else:
                var = tk.StringVar(value='' if value is None else value)
                labelrow=ttk.Frame(cell); labelrow.pack(fill='x')
                ttk.Label(labelrow,text=f.label + (' *' if f.required else ''),font=('Segoe UI',10,'bold')).pack(side='left')
                self.help_icon(labelrow,hint).pack(side='left',padx=(4,0))
                entryrow = ttk.Frame(cell); entryrow.pack(fill='x')
                if f.kind == 'choice':
                    choices = f.choices if f.required else ('',*f.choices)
                    ttk.Combobox(entryrow,textvariable=var,values=choices,state='readonly').pack(side='left',fill='x',expand=True)
                elif f.kind == 'ollama':
                    self.model_widget = ttk.Combobox(entryrow,textvariable=var,values=('',str(f.project_default or '')),state='normal')
                    self.model_widget.pack(side='left',fill='x',expand=True)
                    ttk.Button(entryrow,text='Refresh models',command=self.refresh_models).pack(side='right',padx=(6,0))
                    self.model_status = tk.StringVar(value='Looking for installed models…')
                    status_icon=self.help_icon(entryrow,lambda v=self.model_status:v.get())
                    status_icon.pack(side='right',padx=(4,0))
                else:
                    ttk.Entry(entryrow,textvariable=var).pack(side='left',fill='x',expand=True)
                    if f.kind in ('path','dir') or f.flag in ('--data-dir','--db','--labels','--model','--news-model','--output','--model-output'):
                        ttk.Button(entryrow,text='Browse…',command=lambda f=f,v=var:self.browse_path(f,v)).pack(side='right',padx=(6,0))
                if f.kind == 'ollama':
                    ttk.Label(cell,textvariable=self.model_status,style='Muted.TLabel',wraplength=540,font=('Segoe UI',9)).pack(anchor='w')
            self.fields.append(var)
            if guide and f.flag=='--labels' and command.schema in ('merge-labels','review-import'):
                ttk.Button(entryrow,text='Find returned CSV',command=lambda v=var,k='training' if command.schema=='merge-labels' else 'review':v.set(self.workflow.returned(k))).pack(side='right',padx=4)
            var.trace_add('write',self.update_preview)
        for i,(form,canvas) in enumerate(self.forms):
            if not form.winfo_children(): ttk.Label(form,text='No additional options for this workflow.',style='Muted.TLabel').pack(anchor='w')
            self.tabs.tab(i,text=('Options' if i==0 else 'More options')+f' ({sum(f.advanced == bool(i) for f in self.active_fields)})')
            canvas.configure(height=145 if i==0 else 190)
        basic_count=sum(not f.advanced for f in self.active_fields)
        self.basic_height=min(184,max(76,basic_count*51+12))
        self.resize_options()
        self.update_preview()
        self.update_next()
        if self.model_widget is not None: self.refresh_models()

    def resize_options(self, _event=None):
        # Both tabs request the same height to avoid hidden-tab sizing jumps.
        height=184 if self.tabs.index(self.tabs.select())==1 else getattr(self,'basic_height',76)
        available=self.window.winfo_height()
        if 1 < available < 740:
            height=min(height,76 if self.details_visible.get() else 112)
        for _, canvas in self.forms: canvas.configure(height=height)

    def on_resize(self,event):
        if event.widget is self.window: self.resize_options()

    def scroll_options(self,event):
        widget = self.window.winfo_containing(event.x_root,event.y_root)
        if widget is None: return
        for form,canvas in self.forms:
            parent = widget
            while parent is not None:
                if parent == canvas or parent == form:
                    if isinstance(widget,ttk.Combobox): return
                    direction = -1 if getattr(event,'num',0)==4 or getattr(event,'delta',0)>0 else 1
                    canvas.yview_scroll(direction*3,'units')
                    return 'break'
                parent = getattr(parent,'master',None)

    def browse_path(self,f,var):
        initial = Path(var.get() or str(f.project_default or ''))
        if not var.get() and f.flag=='--labels' and self.current.schema in ('merge-labels','review-import') and (Path.home()/'Downloads').is_dir(): initial=Path.home()/'Downloads'/'returned.csv'
        if not initial.is_absolute(): initial = ROOT / initial
        opts = dict(parent=self.window,initialdir=str(initial.parent if initial.parent.is_dir() else ROOT))
        if f.kind == 'dir':
            name = filedialog.askdirectory(parent=self.window,initialdir=str(initial if initial.is_dir() else ROOT))
        elif f.flag in ('--output','--model-output','--screen-output'):
            ext = '.joblib' if f.flag == '--model-output' else '.csv'
            name = filedialog.asksaveasfilename(**opts,initialfile=initial.name,defaultextension=ext,filetypes=[(ext[1:].upper(),'*'+ext),('All files','*.*')])
        else:
            ext = '.csv' if f.flag in ('--labels','--audit','--screen','--review','--verification','--existing','--candidates','--verified-news','--base') else '.sqlite' if f.flag == '--db' else '.joblib'
            name = filedialog.askopenfilename(**opts,filetypes=[(ext[1:].upper(),'*'+ext),('All files','*.*')])
        if name:
            path = Path(name)
            try: path = path.relative_to(ROOT)
            except ValueError: pass
            var.set(str(path))
            if self.mode.get()=='workflow' and f.flag=='--labels' and self.current.schema in ('merge-labels','review-import'):
                kind='training' if self.current.schema=='merge-labels' else 'review'
                batch=self.workflow.get(kind+'_batch')
                if batch and matches(ROOT/batch,ROOT/path): self.workflow.set(**{kind+'_returned':str(path)})

    def refresh_schema(self):
        self.refresh_btn.configure(state='disabled')
        self.schema_status.set('Checking local CLI options…')
        def work():
            try:
                kwargs = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
                proc = subprocess.run([sys.executable,str(ROOT/'dashboard_schema.py')],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=30,**kwargs)
                if proc.returncode: raise RuntimeError(proc.stderr.strip() or 'Schema discovery failed')
                schema = json.loads(proc.stdout)
                if not all(k in schema for k in ('world','ollama','train','classify','candidates','evaluate','review-export','review-import','review-api','targeted','merge-labels','verify-export','audit-baseline','compare-semantic')): raise ValueError('Incomplete schema')
                self.events.put(('schema',schema))
            except Exception as e: self.events.put(('schema_error',str(e)))
        threading.Thread(target=work,daemon=True).start()

    def refresh_models(self):
        if self.model_widget is None: return
        self.model_request += 1; request = self.model_request
        url = next((v.get().strip() or str(f.project_default) for f,v in zip(self.active_fields,self.fields) if f.flag=='--url'),'http://127.0.0.1:11434')
        self.model_status.set('Checking '+url+' …')
        def work():
            try:
                with urlopen(url.rstrip('/')+'/api/tags',timeout=5) as response:
                    payload = json.load(response)
                names = sorted({m.get('name') or m.get('model') for m in payload['models']} - {None,''})
                self.events.put(('models',(request,names,None)))
            except Exception as e: self.events.put(('models',(request,[],str(e))))
        threading.Thread(target=work,daemon=True).start()

    def current_args(self):
        if len(self.fields) != len(self.active_fields): raise ValueError('Loading options…')
        return build_args(self.current,[v.get() for v in self.fields],self.extra.get())

    def update_preview(self, *_):
        if self.current:
            try:
                self.preview.set(display_cmd(self.current_args()))
            except ValueError as e:
                self.preview.set(str(e))
            if len(self.fields)==len(self.active_fields): self.update_next()

    def copy_command(self):
        try:
            command = display_cmd(self.current_args())
        except ValueError as e:
            messagebox.showerror('Invalid command', str(e), parent=self.window)
            return
        self.window.clipboard_clear()
        self.window.clipboard_append(command)

    def open_results(self):
        self.open_folder(ROOT / 'data' / 'news' / 'predictions')

    def open_folder(self, folder=ROOT):
        try:
            if not folder.is_dir():
                raise OSError(f'Folder does not exist yet: {folder}')
            if os.name == 'nt':
                os.startfile(str(folder))
            else:
                subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(folder)])
        except OSError as e:
            messagebox.showerror('Open folder', str(e), parent=self.window)

    def show_help(self):
        self.running_context=None
        self.launch([*self.current.help_args, '--help'], False)

    def run_selected(self):
        if self.mode.get()=='workflow' and self.current.schema in ('merge-labels','review-import'):
            kind='training' if self.current.schema=='merge-labels' else 'review'
            for f,v in zip(self.active_fields,self.fields):
                if f.flag=='--labels' and not v.get().strip(): v.set(self.workflow.returned(kind))
        try:
            args = self.current_args()
        except ValueError as e:
            messagebox.showerror('Invalid command', str(e), parent=self.window)
            return
        if self.current.schema=='train':
            path=next((v.get().strip() for f,v in zip(self.active_fields,self.fields) if f.flag=='--labels'),'')
            if not (ROOT / path).is_file():
                messagebox.showerror('Training CSV not found','Choose the correct labelled CSV using Browse. The dashboard will not fall back to the Ollama dataset.',parent=self.window)
                return
        if self.mode.get()=='workflow' and self.current.schema in ('targeted','review-export'):
            rec=self.done_steps.get('Screen event candidates',{})
            if not rec or not all(stamp(ROOT/p)==sig for p,sig in rec.get('files',{}).items()):
                messagebox.showerror('Screening required','Run Screen candidates on the current model first, so this batch uses current scores.',parent=self.window); return
        if self.mode.get()=='workflow' and self.current.schema in ('merge-labels','review-import'):
            kind='training' if self.current.schema=='merge-labels' else 'review'
            batch=self.workflow.get(kind+'_batch')
            if batch and self.workflow.get(kind+'_consumed',False):
                messagebox.showerror('Batch already processed','This batch was already merged or imported. Use Next, or export another batch when ready.',parent=self.window); return
            incoming=self.effective('--labels')
            if batch and not matches(ROOT/batch,ROOT/incoming):
                messagebox.showerror('Wrong returned file','Select the labelled reply for the most recent exported batch. Every article ID and headline must match, and every row must have a valid label.',parent=self.window); return
        if self.mode.get()=='workflow' and self.current.schema in ('targeted','review-export'):
            kind='training' if self.current.schema=='targeted' else 'review'
            prior=self.workflow.get(kind+'_batch')
            if prior and not self.workflow.get(kind+'_consumed',False):
                if not messagebox.askyesno('Batch already pending','A batch is waiting for its labelled reply. Export a different batch instead?',parent=self.window): return
            # Never overwrite an earlier export, including after restart.
            for f,v in zip(self.active_fields,self.fields):
                if f.flag=='--output' and (ROOT/str(v.get())).exists(): v.set(self.workflow.unique(self.workflow.pred,kind+'_input'))
            args=self.current_args()
        if self.mode.get()=='workflow' and self.current.name=='Export source verification queue':
            for f,v in zip(self.active_fields,self.fields):
                if f.flag=='--output' and (ROOT/str(v.get())).is_file(): v.set(self.workflow.unique(self.workflow.pred,'verification_queue'))
            args=self.current_args()
        warning = self.current.warning
        if any(a == '--clear-events' or a.startswith('--clear-events=') for a in args):
            warning = 'Clear cached events? This is destructive and cannot be undone from the dashboard.'
        if '--news-reclassify' in args or ('news' in args and 'classify' in args and '--all' in args):
            warning = warning or 'This command updates stored classifications. Continue?'
        if warning and not messagebox.askyesno('Confirm command', warning + '\n\n' + display_cmd(args), parent=self.window):
            return
        self.details_visible.set(False)
        self.toggle_details()
        self.done_steps.pop(self.current.name,None)
        self.workflow.set(done_steps=self.done_steps)
        self.running_context=(self.current, args, {f.flag:self.effective(f.flag) for f in self.active_fields}, self.mode.get())
        self.launch(args, self.in_terminal.get() or self.current.terminal or '--data-count=inspect' in args or ('--data-count' in args and 'inspect' in args))

    def launch(self, args, native):
        if self.busy:
            return
        if not MAIN.is_file():
            messagebox.showerror('main.py not found', f'Place dashboard.py beside main.py.\n\nCurrent folder: {ROOT}', parent=self.window)
            return
        command = [sys.executable, '-u', str(MAIN), *args]
        self.append('\n$ ' + display_cmd(args) + '\n' + '-'*55 + '\n')
        self.busy = True
        self.stopping = False
        self.run_btn.configure(state='disabled')
        self.help_btn.configure(state='disabled')
        self.stop_btn.configure(state='normal')
        self.status.set('Running…')
        self.update_next()
        if native:
            try:
                if os.name != 'nt':
                    raise OSError('Native console mode is supported on Windows. Run the copied command in your terminal on other systems.')
                self.native = subprocess.Popen(command, cwd=ROOT, creationflags=subprocess.CREATE_NEW_CONSOLE)
                self.append('Interactive command opened in a separate console. Its output stays in that console.\n')
                self.status.set('Running in native terminal…')
            except OSError as e:
                self.append(f'Could not start terminal: {e}\n')
                self.finish(None)
            return
        env = os.environ.copy()
        env['PYTHONUNBUFFERED'] = '1'
        env['PYTHONIOENCODING'] = 'utf-8'
        try:
            kwargs = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
            self.proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, encoding='utf-8', errors='replace', bufsize=1, **kwargs)
        except OSError as e:
            self.append(f'Could not start command: {e}\n')
            self.finish(None)
            return
        threading.Thread(target=self.read_output, args=(self.proc,), daemon=True).start()

    def read_output(self, proc):
        try:
            assert proc.stdout is not None
            with proc.stdout:
                for line in proc.stdout:
                    self.events.put(('output', line))
        except (OSError, ValueError) as e:
            self.events.put(('output', f'Output reader: {e}\n'))
        finally:
            self.events.put(('done', proc.wait()))

    def poll(self):
        chunks = []
        # Bound each polling cycle so high-volume output does not freeze the UI.
        for _ in range(500):
            try:
                kind, val = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'output':
                chunks.append(val)
            elif kind == 'schema':
                global SCHEMA
                self.refresh_btn.configure(state='normal')
                self.schema_status.set('Options verified against local CLI')
                if val != SCHEMA and not self.busy:
                    SCHEMA = val
                    self.select(self.current)
            elif kind == 'schema_error':
                self.refresh_btn.configure(state='normal')
                self.schema_status.set('Local CLI check failed; using bundled options. See log.')
                self.append('Option discovery: '+val+'\n')
            elif kind == 'models':
                request,names,error = val
                if request == self.model_request and self.model_widget is not None:
                    default = next((str(f.project_default or '') for f in self.active_fields if f.kind=='ollama'),'')
                    self.model_widget.configure(values=tuple(dict.fromkeys(['',default,*names])))
                    if error:
                        self.model_status.set('Ollama unavailable — start Ollama or enter a tag manually.')
                    else:
                        self.model_status.set(f'{len(names)} installed model(s). '+('Default not installed — select a model.' if default and default not in names else 'Blank = project default.'))
            else:
                if chunks:
                    self.append(''.join(chunks))
                    chunks.clear()
                self.finish(val)
        if chunks:
            self.append(''.join(chunks))
        if self.native is not None:
            code = self.native.poll()
            if code is not None:
                self.finish(code)
        self.window.after(60, self.poll)

    def finish(self, code):
        self.append(f'\n[Command finished: exit code {code}]\n' if code is not None else '\n[Command did not start]\n')
        self.status.set('Stopped' if self.stopping else 'Completed successfully' if code == 0 else 'Command failed — see output')
        context=self.running_context; self.running_context=None
        if code==0 and not self.stopping and context:
            try: self.record_success(*context)
            except (OSError,ValueError,TypeError) as e: self.append('Workflow state could not be saved: '+str(e)+'\n')
        self.proc = self.native = None
        self.busy = self.stopping = False
        self.run_btn.configure(state='normal')
        self.help_btn.configure(state='normal')
        self.stop_btn.configure(state='disabled')
        self.update_next()

    def record_success(self,command,args,values,mode):
        w=self.workflow; k=command.schema; updates={}; paths=[]
        def path(flag): return str(values.get(flag) or '')
        if k=='train':
            updates.update(training=path('--labels'),model=path('--model-output')); paths=[path('--labels'),path('--model-output')]
            self.done_steps.clear()
        elif k in ('evaluate','candidates'):
            updates['screen_settings']={f:str(values[f]) for f in ('--profile','--event-threshold','--binary-threshold','--db') if values.get(f) is not None}
            updates['model']=path('--model'); paths=[path('--model'),path('--db'),path('--output')]
            if k=='candidates': updates.update(candidates=path('--output'),screen=path('--screen-output')); paths.append(path('--screen-output'))
        elif k in ('targeted','review-export'):
            kind='training' if k=='targeted' else 'review'; updates.update({kind+'_batch':path('--output'),kind+'_returned':'',kind+'_consumed':False}); paths=[path('--output')]
            self.done_steps.pop('Merge training labels' if kind=='training' else 'Import semantic labels',None)
        elif k=='merge-labels':
            self.done_steps.pop('Export targeted training batch',None)
            updates.update(training=path('--output'),training_returned=path('--labels'),training_consumed=True,merge_output=None); paths=[path('--output'),path('--base'),path('--labels')]
        elif k=='review-import':
            self.done_steps.pop('Export semantic review batch',None)
            updates.update(review_store=path('--output'),review_returned=path('--labels'),review_consumed=True); paths=[path('--output'),path('--labels')]
        elif command.name=='Export source verification queue': updates['verification']=path('--output'); paths=[path('--output')]
        elif command.name=='Build verified event feed': updates['verified_feed']=path('--output'); paths=[path('--output'),path('--verification')]
        # A command-list run can update shared data but must not mark a guided step complete unless same args.
        if k in ('targeted','review-export','merge-labels','review-import','train','evaluate','candidates','verify-export') or command.name=='Build verified world state':
            files={p:stamp(ROOT/p) for p in paths if p}
            if all(sig is not None for sig in files.values()): self.done_steps[command.name]={'args':args,'files':files,'effective':values}
            updates['done_steps']=self.done_steps
            w.set(**updates)
        if k in ('targeted','review-export') and path('--output'):
            self.append('\nBatch saved: '+path('--output')+'\nUpload this CSV to ChatGPT, save the labelled reply, then click Next.\n')

    def stop(self):
        proc = self.native or self.proc
        if not proc or proc.poll() is not None:
            return
        if messagebox.askyesno('Stop command', 'Stop the running Python process? A partially completed operation may have written data. Prefer Esc/Ctrl+C inside native terminals where appropriate.', parent=self.window):
            self.stopping = True
            self.status.set('Stopping…')
            try:
                proc.terminate()
            except OSError as e:
                self.append(f'Unable to stop: {e}\n')

    def append(self, text):
        self.log.configure(state='normal')
        at_bottom = self.log.yview()[1] >= .99
        self.log.insert('end', text)
        if at_bottom:
            self.log.see('end')
        self.log.configure(state='disabled')

    def clear_log(self):
        self.log.configure(state='normal')
        self.log.delete('1.0', 'end')
        self.log.configure(state='disabled')

    def save_log(self):
        filename = filedialog.asksaveasfilename(parent=self.window, defaultextension='.txt', filetypes=[('Text log', '*.txt')], initialfile='nvda_command_log.txt')
        if filename:
            try:
                Path(filename).write_text(self.log.get('1.0', 'end-1c'), encoding='utf-8')
            except OSError as e:
                messagebox.showerror('Save log', str(e), parent=self.window)

    def close(self):
        if self.busy:
            messagebox.showinfo('Command running', 'Finish or stop the current command before closing the dashboard.', parent=self.window)
            return
        if self.mode.get()=='workflow' and self.current and self.current.schema in ('merge-labels','review-import'):
            kind='training' if self.current.schema=='merge-labels' else 'review'
            batch=self.workflow.get(kind+'_batch'); selected=self.effective('--labels')
            if batch and selected and matches(ROOT/batch,ROOT/selected): self.workflow.set(**{kind+'_returned':selected})
        self.window.destroy()


if __name__ == '__main__':
    app = tk.Tk()
    Dashboard(app)
    app.mainloop()
