"""pBrain local control experiment."""

import os
import sys
from pathlib import Path

# The supplied scorer imports make_data as a top-level module.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "starter"))

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
