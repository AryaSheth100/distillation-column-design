import os
import sys

import matplotlib
matplotlib.use("Agg")

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
DOCS = os.path.join(ROOT, "docs")
