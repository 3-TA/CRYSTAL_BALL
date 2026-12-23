CRYSTAL BALL / NVDA — Command Centre v2

Extract all four dashboard files into the main NVDA directory, beside main.py.
Replace the previous dashboard.py and launch_dashboard.bat when prompted.
Launch by double-clicking launch_dashboard.bat or running python dashboard.py.

Main options shows the most important settings; More options exposes additional
arguments for the selected workflow. Each option shows its meaning, exact CLI flag
and default. Blank optional fields use the project's default. File inputs have
Browse buttons; choose trusted local model files only.

The Ollama model list is read from the configured server's /api/tags endpoint.
Start Ollama, choose Label a random subset, and use Refresh models as necessary.
Set the server URL under More options if using a non-default endpoint. The default
model is shown even if not installed; the status indicates whether it was found.
No models are downloaded by the dashboard.

At startup, Refresh options reads the local argparse definitions in a separate
Python process without executing the selected operations. If that fails, the GUI
uses a bundled snapshot of the supplied NVDA CLI and shows a warning in the log.
New ordinary optional arguments for the classifier, Ollama labeller and full data
refresh can appear automatically; new subcommands or unusual parser structures
may require updating the dashboard. Custom main.py command remains available.

The supported classifier workflows in the supplied source are train and classify.
The obsolete predict/audit/predict-csv/train-subset presets were removed. Training
subsets are available via Train on labelled dataset -> Article count.
The optional standalone restore_financial_data.py is not part of this launcher.

Tested against the supplied NVDA argparse definitions, Linux Tk GUI and simulated
Ollama API (online and offline). Windows terminal interaction and a real local
Ollama inference run were not tested. No project data or classifiers were modified.
