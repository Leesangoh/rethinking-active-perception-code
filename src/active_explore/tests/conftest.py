"""CPU tests for the actor; no simulator start, no model endpoint.

Run from the repository root:

    python -m pytest -q -p no:cacheprovider src/active_explore/tests

Requirements: pytest, jsonschema, numpy, scipy, Pillow, httpx and openai.
OmniGibson, torch and cv2 are stubbed where the code under test imports them.
Tests that read real question files use the ESI-Bench dataset directory
``json_clean`` given by ESI_DATASET_ROOT (default: <repository>/dataset/json_clean)
and are skipped when it is absent.
"""
from pathlib import Path
import sys

ACTOR = Path(__file__).resolve().parents[1]
if str(ACTOR) not in sys.path:
    sys.path.insert(0, str(ACTOR))
