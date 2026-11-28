"""Temporary compatibility boundary to version-pinned reverse engineering code."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / 'native-engine-research'
if str(NATIVE) not in sys.path:
    sys.path.insert(0, str(NATIVE))
