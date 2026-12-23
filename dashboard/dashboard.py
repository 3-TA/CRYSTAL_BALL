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
from dataclasses import dataclass
from tkinter import ttk, messagebox, filedialog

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
        return {'world': (), 'train': ('news','train'), 'classify': ('news','classify'), 'ollama': ('ollama','label'), 'custom': ()}[self.schema]

    @property
    def fields(self):
        return fields_for(self, SCHEMA)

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
    Command('Classifier','Train on labelled dataset','Fit the TF-IDF classifier on independent labels. Blank count uses all labels. All five classes must be represented.',('news','train'),'train',('--labels','--count','--model-output'),warning='Train classifier? The selected model output may be overwritten.'),
    Command('Classifier','Classify a random subset','Classify unseen articles and export a CSV. SQLite is unchanged; independently labelled IDs are excluded.',('news','classify'),'classify',('--count','--output','--model'),overrides=(('--count','500'),)),
    Command('Classifier','Classify entire archive','Classify all eligible articles, update SQLite, rebuild stories and refresh the snapshot.',('news','classify','--all'),'classify',('--output','--model'),warning='Run archive-wide classification? Stored classifications will be updated.'),
    Command('Maintenance','Reclassify stored news','Rebuild stored classifications, stories and snapshot without downloading news.',('--news-reclassify',),basic=('--news-model','--data-dir'),advanced=('--asof','--verbose'),warning='Reclassify stored news? Existing model classifications will be replaced.'),
    Command('Maintenance','Clear cached events','Clear selected event records and remove the stale snapshot. Raw HTTP cache is retained.',basic=('--clear-events','--data-dir'),overrides=(('--clear-events','news'),),warning='Clear selected cached events? This is destructive.'),
    Command('Advanced','Custom main.py command','For newly added commands or unusual combinations. Enter arguments without python main.py; use Command help for root options.',schema='custom'),
)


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
        if flag in fixed or flag not in rows or (command.schema == 'classify' and flag == '--all') or (command.schema == 'classify' and '--all' in fixed and flag == '--count'):
            continue
        r = rows[flag]
        if r['kind'] == 'unsupported':
            continue
        kind = r['kind']
        label = LABEL_NAMES.get(flag,flag[2:].replace('-',' ').capitalize())
        hint = r['help'] or HINTS.get(flag,'Set this option to override the project default.')
        if flag == '--data-dir': kind = 'dir'
        if flag == '--model' and command.schema == 'ollama':
            kind = 'ollama'; label = 'Ollama model'; hint = 'Choose an installed model, or type its exact Ollama tag. Refresh reads the configured server; it does not download models.'
        if flag == '--output' and command.schema == 'ollama':
            hint = 'Independent label CSV; existing valid labels are retained and new labels appended.'
        if flag == '--count' and command.schema == 'train':
            hint = 'Train on a random subset of independent labels. Leave blank to use all.'
        if flag == '--count' and command.schema == 'classify':
            hint = HINTS[flag]
        default = overrides.get(flag, False if kind == 'bool' else '')
        required = r['required'] or flag in overrides and flag in ('--clear-events','--count')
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
                if field.flag not in ('--seed','--retries') and number <= 0: raise ValueError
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
        self.window.geometry('1240x870')
        self.window.minsize(880, 650)
        self.window.configure(bg='#eef2f6')
        self.setup_style()
        self.build_ui()
        self.extra.trace_add('write', self.update_preview)
        self.in_terminal.trace_add('write', self.update_preview)
        self.select(COMMANDS[0])
        self.window.after(60, self.poll)
        self.window.after(100, self.refresh_schema)
        self.window.protocol('WM_DELETE_WINDOW', self.close)
        if not MAIN.is_file():
            self.status.set('main.py not found — move dashboard.py into the NVDA folder')
            self.append('Place this dashboard beside the project main.py.\n')

    def setup_style(self):
        s = ttk.Style(self.window)
        s.theme_use('clam')
        s.configure('.', font=('Segoe UI', 10), foreground='#1b2b3c', background='#ffffff')
        s.configure('TFrame', background='#ffffff')
        s.configure('TLabel', background='#ffffff')
        s.configure('TButton', padding=(10, 6))
        s.configure('Primary.TButton', background='#176b65', foreground='#ffffff', font=('Segoe UI', 10, 'bold'))
        s.map('Primary.TButton', background=[('disabled','#a7b9b7'), ('active','#10534e')], foreground=[('disabled','#f1f5f5')])
        s.configure('Title.TLabel', font=('Segoe UI', 19, 'bold'))
        s.configure('Muted.TLabel', foreground='#526479')
        s.configure('TCheckbutton', background='#ffffff')
        s.configure('Treeview', background='#142638', fieldbackground='#142638', foreground='#e3eaf1', rowheight=29, borderwidth=0, font=('Segoe UI', 10))
        s.map('Treeview', background=[('selected','#236b68')], foreground=[('selected','#ffffff')])

    def build_ui(self):
        header = tk.Frame(self.window, bg='#112233', padx=20, pady=13)
        header.pack(fill='x')
        tk.Label(header, text='CRYSTAL BALL  /  NVDA', bg='#112233', fg='#ffffff', font=('Segoe UI', 16, 'bold')).pack(side='left')
        tk.Label(header, text='COMMAND CENTRE', bg='#112233', fg='#9eb8ca', font=('Segoe UI', 10)).pack(side='right')
        body = ttk.Panedwindow(self.window, orient='horizontal')
        body.pack(fill='both', expand=True, padx=12, pady=12)
        nav = tk.Frame(body, bg='#142638', width=245)
        body.add(nav, weight=0)
        tk.Label(nav, text='WORKFLOWS', bg='#142638', fg='#9eb8ca', font=('Segoe UI', 10, 'bold'), padx=12, pady=12).pack(anchor='w')
        nav_list = tk.Frame(nav, bg='#142638')
        nav_list.pack(fill='both', expand=True)
        self.tree = ttk.Treeview(nav_list, show='tree', selectmode='browse')
        tree_scroll = ttk.Scrollbar(nav_list, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)
        tree_scroll.pack(side='right', fill='y')
        self.tree.pack(side='left', fill='both', expand=True)
        self.tree.column('#0', width=230, minwidth=180, stretch=True)
        groups = {}
        self.tree.tag_configure('group', foreground='#a4c6d7', font=('Segoe UI', 10, 'bold'))
        for i, c in enumerate(COMMANDS):
            if c.group not in groups:
                groups[c.group] = self.tree.insert('', 'end', text=c.group, open=True, tags=('group',))
            self.tree.insert(groups[c.group], 'end', iid=f'cmd{i}', text=c.name)
        self.tree.bind('<<TreeviewSelect>>', self.on_tree)
        self.tree.selection_set('cmd0')
        self.tree.focus('cmd0')
        tk.Label(nav, text='Select a workflow to configure it.', wraplength=205, justify='left', bg='#142638', fg='#9eb8ca', padx=12, pady=12).pack(anchor='w')

        right = ttk.Panedwindow(body, orient='vertical')
        body.add(right, weight=1)
        top = ttk.Frame(right, padding=15)
        right.add(top, weight=0)
        ttk.Label(top, textvariable=self.heading, style='Title.TLabel').pack(anchor='w')
        desc = ttk.Label(top, textvariable=self.description, style='Muted.TLabel', wraplength=670, justify='left')
        desc.pack(anchor='w', fill='x', pady=(3, 9))
        top.bind('<Configure>', lambda e: desc.configure(wraplength=max(300, e.width-35)))
        self.tabs = ttk.Notebook(top)
        self.tabs.pack(fill='both', expand=True)
        self.forms = []
        for tab_name in ('Main options', 'More options'):
            outer = ttk.Frame(self.tabs)
            self.tabs.add(outer, text=tab_name)
            canvas = tk.Canvas(outer, height=270, background='white', highlightthickness=0)
            scroll = ttk.Scrollbar(outer, orient='vertical', command=canvas.yview)
            canvas.configure(yscrollcommand=scroll.set)
            scroll.pack(side='right', fill='y'); canvas.pack(side='left', fill='both', expand=True)
            form = ttk.Frame(canvas, padding=(8, 7))
            item = canvas.create_window((0,0), window=form, anchor='nw')
            form.bind('<Configure>', lambda e, c=canvas: c.configure(scrollregion=c.bbox('all')))
            canvas.bind('<Configure>', lambda e,c=canvas,i=item: c.itemconfigure(i,width=e.width))
            self.forms.append((form,canvas))
        self.window.bind_all('<MouseWheel>', self.scroll_options, add='+')
        self.window.bind_all('<Button-4>', self.scroll_options, add='+')
        self.window.bind_all('<Button-5>', self.scroll_options, add='+')
        self.custom_frame = ttk.Frame(top)
        ttk.Label(self.custom_frame, text='Custom main.py arguments (advanced users only)').pack(anchor='w')
        ttk.Entry(self.custom_frame,textvariable=self.extra).pack(fill='x')
        bar = ttk.Frame(top); bar.pack(fill='x',pady=(4,0))
        ttk.Label(bar,textvariable=self.schema_status,style='Muted.TLabel',wraplength=550).pack(side='left',fill='x',expand=True)
        self.refresh_btn = ttk.Button(bar,text='Refresh options',command=self.refresh_schema)
        self.refresh_btn.pack(side='right')
        ttk.Checkbutton(top, text='Open in native terminal (for interactive commands)', variable=self.in_terminal).pack(anchor='w', pady=(6, 4))
        ttk.Label(top, text='COMMAND PREVIEW', style='Muted.TLabel', font=('Segoe UI', 9, 'bold')).pack(anchor='w', pady=(5, 2))
        ttk.Entry(top, textvariable=self.preview, state='readonly', font=('Consolas', 10)).pack(fill='x')
        actions = ttk.Frame(top)
        actions.pack(fill='x', pady=(9, 0))
        self.run_btn = ttk.Button(actions, text='Run command', style='Primary.TButton', command=self.run_selected)
        self.run_btn.pack(side='left')
        self.stop_btn = ttk.Button(actions, text='Stop', command=self.stop, state='disabled')
        self.stop_btn.pack(side='left', padx=5)
        self.help_btn = ttk.Button(actions, text='Command help', command=self.show_help)
        self.help_btn.pack(side='left', padx=5)
        ttk.Button(actions, text='Copy command', command=self.copy_command).pack(side='left', padx=5)
        ttk.Button(actions, text='Open folder', command=self.open_folder).pack(side='right')

        output = ttk.Frame(right, padding=10)
        right.add(output, weight=1)
        out_head = ttk.Frame(output)
        out_head.pack(fill='x', pady=(0, 5))
        ttk.Label(out_head, text='TERMINAL OUTPUT', font=('Segoe UI', 10, 'bold')).pack(side='left')
        ttk.Button(out_head, text='Clear', command=self.clear_log).pack(side='right')
        ttk.Button(out_head, text='Save log', command=self.save_log).pack(side='right', padx=5)
        log_frame = ttk.Frame(output)
        log_frame.pack(fill='both', expand=True)
        self.log = tk.Text(log_frame, bg='#101d2b', fg='#dbe7f2', insertbackground='white', font=('Consolas', 10), wrap='word', relief='flat', padx=10, pady=8, height=10, state='disabled')
        yscroll = ttk.Scrollbar(log_frame, orient='vertical', command=self.log.yview)
        self.log.configure(yscrollcommand=yscroll.set)
        yscroll.pack(side='right', fill='y')
        self.log.pack(side='left', fill='both', expand=True)
        footer = tk.Frame(self.window, bg='#eef2f6', padx=15, pady=5)
        footer.pack(fill='x')
        tk.Label(footer, textvariable=self.status, bg='#eef2f6', fg='#176b65', font=('Segoe UI', 10, 'bold')).pack(side='left')
        tk.Label(footer, text=f'Python {sys.version_info.major}.{sys.version_info.minor}   |   {ROOT.name}', bg='#eef2f6', fg='#526479', font=('Segoe UI', 9)).pack(side='right')

    def on_tree(self, _event=None):
        selected = self.tree.selection()
        if selected and selected[0].startswith('cmd'):
            c = COMMANDS[int(selected[0][3:])]
            if c is not self.current:
                self.select(c)

    def select(self, command):
        if self.current:
            self.history[self.current.name] = ({f.flag:v.get() for f,v in zip(self.active_fields,self.fields)}, self.extra.get(), self.in_terminal.get())
        self.current = command
        old = self.history.get(command.name)
        self.heading.set(command.name)
        self.description.set(command.description)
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
            value = old[0].get(f.flag,f.default) if old else f.default
            cell = ttk.Frame(form); cell.pack(fill='x',pady=(0,9))
            if f.kind == 'bool':
                var = tk.BooleanVar(value=value)
                ttk.Checkbutton(cell,text=f.label,variable=var).pack(anchor='w')
            else:
                var = tk.StringVar(value=value)
                ttk.Label(cell,text=f.label + (' *' if f.required else ''),font=('Segoe UI',10,'bold')).pack(anchor='w')
                entryrow = ttk.Frame(cell); entryrow.pack(fill='x')
                if f.kind == 'choice':
                    choices = f.choices if f.required else ('',*f.choices)
                    ttk.Combobox(entryrow,textvariable=var,values=choices,state='readonly').pack(side='left',fill='x',expand=True)
                elif f.kind == 'ollama':
                    self.model_widget = ttk.Combobox(entryrow,textvariable=var,values=('',str(f.project_default or '')),state='normal')
                    self.model_widget.pack(side='left',fill='x',expand=True)
                    ttk.Button(entryrow,text='Refresh models',command=self.refresh_models).pack(side='right',padx=(6,0))
                    self.model_status = tk.StringVar(value='Looking for installed models…')
                else:
                    ttk.Entry(entryrow,textvariable=var).pack(side='left',fill='x',expand=True)
                    if f.kind in ('path','dir') or f.flag in ('--data-dir','--db','--labels','--model','--news-model','--output','--model-output'):
                        ttk.Button(entryrow,text='Browse…',command=lambda f=f,v=var:self.browse_path(f,v)).pack(side='right',padx=(6,0))
            default = f.project_default
            default_text = ('Off' if default is False else 'On' if default is True else 'not set / automatic' if default is None else str(default))
            hint = f'{f.help}  [{f.flag}]  ' + (f'Required; suggested: {f.default}.' if f.required and f.default else 'Required.' if f.required else f'Default: {default_text}.')
            if f.kind != 'bool' and not f.required: hint += ' Blank = default.'
            desc = ttk.Label(cell,text=hint,style='Muted.TLabel',wraplength=650,justify='left')
            desc.pack(anchor='w',fill='x',pady=(2,0))
            cell.bind('<Configure>',lambda e,l=desc:l.configure(wraplength=max(200,e.width-8)))
            if f.kind == 'ollama':
                ttk.Label(cell,textvariable=self.model_status,style='Muted.TLabel',wraplength=600).pack(anchor='w')
            self.fields.append(var)
            var.trace_add('write',self.update_preview)
        for i,(form,canvas) in enumerate(self.forms):
            if not form.winfo_children(): ttk.Label(form,text='No additional options for this workflow.',style='Muted.TLabel').pack(anchor='w')
            self.tabs.tab(i,text=('Main options' if i==0 else 'More options')+f' ({sum(f.advanced == bool(i) for f in self.active_fields)})')
        self.update_preview()
        if self.model_widget is not None: self.refresh_models()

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
        if not initial.is_absolute(): initial = ROOT / initial
        opts = dict(parent=self.window,initialdir=str(initial.parent if initial.parent.is_dir() else ROOT))
        if f.kind == 'dir':
            name = filedialog.askdirectory(parent=self.window,initialdir=str(initial if initial.is_dir() else ROOT))
        elif f.flag in ('--output','--model-output'):
            ext = '.joblib' if f.flag == '--model-output' else '.csv'
            name = filedialog.asksaveasfilename(**opts,initialfile=initial.name,defaultextension=ext,filetypes=[(ext[1:].upper(),'*'+ext),('All files','*.*')])
        else:
            ext = '.csv' if f.flag == '--labels' else '.sqlite' if f.flag == '--db' else '.joblib'
            name = filedialog.askopenfilename(**opts,filetypes=[(ext[1:].upper(),'*'+ext),('All files','*.*')])
        if name:
            path = Path(name)
            try: path = path.relative_to(ROOT)
            except ValueError: pass
            var.set(str(path))

    def refresh_schema(self):
        self.refresh_btn.configure(state='disabled')
        self.schema_status.set('Checking local CLI options…')
        def work():
            try:
                kwargs = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
                proc = subprocess.run([sys.executable,str(ROOT/'dashboard_schema.py')],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=30,**kwargs)
                if proc.returncode: raise RuntimeError(proc.stderr.strip() or 'Schema discovery failed')
                schema = json.loads(proc.stdout)
                if not all(k in schema for k in ('world','ollama','train','classify')): raise ValueError('Incomplete schema')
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

    def copy_command(self):
        try:
            command = display_cmd(self.current_args())
        except ValueError as e:
            messagebox.showerror('Invalid command', str(e), parent=self.window)
            return
        self.window.clipboard_clear()
        self.window.clipboard_append(command)

    def open_folder(self):
        try:
            if os.name == 'nt':
                os.startfile(str(ROOT))
            else:
                subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(ROOT)])
        except OSError as e:
            messagebox.showerror('Open folder', str(e), parent=self.window)

    def show_help(self):
        self.launch([*self.current.help_args, '--help'], False)

    def run_selected(self):
        try:
            args = self.current_args()
        except ValueError as e:
            messagebox.showerror('Invalid command', str(e), parent=self.window)
            return
        warning = self.current.warning
        if any(a == '--clear-events' or a.startswith('--clear-events=') for a in args):
            warning = 'Clear cached events? This is destructive and cannot be undone from the dashboard.'
        if '--news-reclassify' in args or ('news' in args and 'classify' in args and '--all' in args):
            warning = warning or 'This command updates stored classifications. Continue?'
        if warning and not messagebox.askyesno('Confirm command', warning + '\n\n' + display_cmd(args), parent=self.window):
            return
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
                if val != SCHEMA:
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
                        self.model_status.set('Could not list models. Start Ollama, verify URL, then Refresh models. You can still enter a tag manually.')
                    else:
                        self.model_status.set(f'{len(names)} installed model(s). '+('Project default is not listed; choose an installed model.' if default and default not in names else 'Blank uses project default.'))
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
        self.proc = self.native = None
        self.busy = self.stopping = False
        self.run_btn.configure(state='normal')
        self.help_btn.configure(state='normal')
        self.stop_btn.configure(state='disabled')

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
        self.window.destroy()


if __name__ == '__main__':
    app = tk.Tk()
    Dashboard(app)
    app.mainloop()
