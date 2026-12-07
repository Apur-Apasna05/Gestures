"""
Main ASGI application entrypoint for Samvaad backend server.
Re-exports FastAPI app instance from backend.server.app.
"""

import sys
from pathlib import Path

# Add project root and backend dir to sys.path
CURRENT_FILE = Path(__file__).resolve()
BACKEND_DIR = CURRENT_FILE.parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

for path_str in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from backend.server.app import app

__all__ = ["app"]
