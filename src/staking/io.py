import json
import sys 
from datetime import datetime, timezone
from pathlib import Path

from . import config

# Defining function for creating results folders
def results_dir(name):
    path = config.RESULTS_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path

# Defining functions to handle JSON
def _default(obj):
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)

def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Writing to a temp file, then rename
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_default) + "\n")
    tmp.replace(path)
    return path

def load_json(path):
    return json.loads(Path(path).read_text())


# Defining functions to save tables and figures
def save_table(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path

def save_fig(fig, path, dpi=200):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")


# Defining functions to return datetime and colab
def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def in_colab():
    return "google.colab" in sys.modules
