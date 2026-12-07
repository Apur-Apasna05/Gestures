"""
Samvaad (SignBridge) — Web Server & Accessibility Dashboard Launcher
Runs FastAPI backend with Uvicorn on http://127.0.0.1:8000
"""

import sys
import uvicorn
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] (%(name)s) %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

if __name__ == "__main__":
    print("================================================================")
    print("  SAMVAAD — AI Multimodal Web Server & Accessibility Dashboard  ")
    print("  Starting on http://127.0.0.1:8000                             ")
    print("  Access the full real-time dashboard from any modern browser.  ")
    print("================================================================")
    uvicorn.run("backend.server.app:app", host="127.0.0.1", port=8000, reload=False)
