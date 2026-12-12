"""Entry point for Streamlit Community Cloud."""
from pathlib import Path
import runpy
import sys

demo_dir = Path(__file__).resolve().parent / "demo"
sys.path.insert(0, str(demo_dir))
runpy.run_path(str(demo_dir / "app.py"), run_name="__main__")
