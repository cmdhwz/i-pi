"""Compatibility entry point for the resident DeePMD CLI."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ipi.pes.dp_tools.resident_cli import main

if __name__ == "__main__":
    main()
