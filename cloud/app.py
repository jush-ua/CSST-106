"""Streamlit Community Cloud entry point; local app.py remains unchanged."""
import os
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('CSST106_DATA', str(Path(tempfile.gettempdir())/'csst106-demo-data'))
os.environ.setdefault('CSST106_RUNS', str(Path(tempfile.gettempdir())/'csst106-demo-runs'))
from hosted_app import main
main()
