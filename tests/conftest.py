"""Test-wide settings: no network calls from Gradio or Hugging Face during tests."""

import os
import sys

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "scripts")):  # app.py and the scripts are importable in tests
    if p not in sys.path:
        sys.path.insert(0, p)
