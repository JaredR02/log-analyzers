# Log Analyzers

Two marimo notebooks:

| Notebook | Logs it reads |
| --- | --- |
| `Drone_Log_Analyzer.py` | PX4 `.ulg`, ArduPilot `.bin` |
| `Rover_Log_Analyzer.py` | PX4 `.ulg`, ArduPilot `.bin`, MAVLink `.tlog`, mesh radio link-state `.log` |

## Set up on a new PC

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). On Windows:

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Copy this folder to the PC. Leave out `.venv`: it only works on the PC it was made on.
3. In this folder, run:

   ```sh
   uv sync --locked
   ```

uv downloads Python 3.12 if needed and installs the exact package versions in `uv.lock`. The first sync needs internet access.

## Run

```sh
uv run marimo edit Drone_Log_Analyzer.py
uv run marimo edit Rover_Log_Analyzer.py
```

Use `marimo run` instead of `marimo edit` to open a notebook as a read-only app.

## Logs and settings

- Put logs in `logs/drone` and `logs/rover`, or type another folder into the notebook's **Log directory** box.
- Each notebook saves its own custom fields and plot selection, in the `drone_*.json` and `rover_*.json` files.
- The rover notebook also lists radio trials from a `trials/` folder next to it, if there is one.
