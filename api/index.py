import sys
from pathlib import Path

# Add root directory to sys.path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

# Import the existing dashboard handler
from code.ui.server import ClaimsUIDashboardHandler

class handler(ClaimsUIDashboardHandler):
    pass
