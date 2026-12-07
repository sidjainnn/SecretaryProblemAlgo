import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
SIM = os.path.join(ROOT, "results", "sim")
SWITCH = os.path.join(ROOT, "results", "switch_log")
os.makedirs(SIM, exist_ok=True)
os.makedirs(SWITCH, exist_ok=True)


def git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def write_meta(name, **kw):
    kw["git_rev"] = git_rev()
    with open(os.path.join(SIM, f"{name}_meta.json"), "w") as f:
        json.dump(kw, f, indent=2, default=str)
