from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / "Scripts" / "python.exe" if os.name == "nt" else VENV / "bin" / "python"


def main() -> int:
    if not PYTHON.exists():
        print("Virtual environment not found. Run setup.bat first.")
        return 1
    return subprocess.call([str(PYTHON), str(ROOT / "main.py")], cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
