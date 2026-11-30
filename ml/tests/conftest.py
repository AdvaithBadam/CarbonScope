import sys
from pathlib import Path

# Make `import carbonscope_ml` work when running pytest from the repo root or from ml/.
ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
