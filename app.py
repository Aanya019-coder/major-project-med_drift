"""Root entry point for Streamlit Cloud and local hosting.

Automatically adds project root to sys.path and executes the Clinical AI Drift Cockpit.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ui.streamlit_app import main

if __name__ == "__main__":
    main()
