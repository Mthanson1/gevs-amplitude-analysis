import sys
from pathlib import Path

import matplotlib

# Headless backend for all tests: plotting must never require a display,
# and the default TkAgg backend is unsafe once worker threads exist.
matplotlib.use("Agg", force=True)

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))