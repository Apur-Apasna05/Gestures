"""
Samvaad (SignBridge) — Desktop Application Runner
Launches the full real-time multimodal sign language recognition pipeline with OpenCV HUD.
"""

import sys
import logging
from backend.main import run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] (%(name)s) %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

if __name__ == "__main__":
    print("================================================================")
    print("  SAMVAAD — AI Multimodal Sign Language Communication System   ")
    print("  Full Desktop Pipeline Active                                 ")
    print("  Keys: [Q] Quit | [C] Clear | [ENTER] Commit | [V] TTS Toggle  ")
    print("        [H] Lang Toggle | [P] Partner Reply Simulation          ")
    print("================================================================")
    run_pipeline()
