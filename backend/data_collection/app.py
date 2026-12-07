"""
Interactive Data Collection Application for Samvaad.

Provides an OpenCV visual interface for recording static and dynamic sign
language datasets with real-time feedback, countdowns, and progress meters.
"""

import logging
import signal
import sys
import time
from pathlib import Path
from typing import List, Optional
import cv2
import numpy as np

from backend.config.settings import Settings
from backend.config.vocabulary import VocabularyConfig, vocabulary_config
from backend.camera.camera import CameraManager
from backend.camera.exceptions import CameraError, CameraUnavailableError
from backend.hand_detection.detector import HandDetector
from backend.hand_detection.visualizer import HandVisualizer
from backend.hand_detection.models import HandDetectionResult
from backend.data_collection.collector import DatasetCollector
from backend.data_collection.exporter import export_consolidated_dataset

logger = logging.getLogger("backend.data_collection.app")

_stop_requested = False


def _signal_handler(signum, frame):
    global _stop_requested
    logger.info("Termination signal received. Exiting data collection...")
    _stop_requested = True


class DataCollectionApp:
    """
    Interactive application for recording multimodal sign datasets.
    """

    def __init__(
        self,
        app_settings: Optional[Settings] = None,
        vocab: Optional[VocabularyConfig] = None,
        collector_name: str = "default_collector",
    ) -> None:
        self.settings = app_settings or Settings()
        self.vocab = vocab or vocabulary_config
        self.collector = DatasetCollector(
            base_dir="data",
            vocab_config=self.vocab,
            collector_name=collector_name,
        )

        self.cam_manager = CameraManager(config=self.settings.camera)
        self.detector = HandDetector(config=self.settings.hand_detection)
        self.visualizer = HandVisualizer()

        # State machine
        self.mode = "STATIC"  # "STATIC" or "SEQUENCE"
        self.static_index = 0
        self.dynamic_index = 0

        # Burst capture state
        self.is_bursting = False
        self.burst_target = 20
        self.burst_collected = 0
        self.last_burst_time = 0.0

        # Sequence recording state
        self.is_recording_sequence = False
        self.is_counting_down = False
        self.countdown_start_time = 0.0
        self.countdown_duration = 2.0  # seconds
        self.recorded_sequence: List[HandDetectionResult] = []

        # User feedback notification banner
        self.status_message = "Ready. Press [SPACE] to capture."
        self.status_color = (0, 255, 128)  # Green
        self.status_time = time.time()

    @property
    def current_label(self) -> str:
        """Return currently selected vocabulary label."""
        if self.mode == "STATIC":
            if 0 <= self.static_index < len(self.vocab.static_classes):
                return self.vocab.static_classes[self.static_index]
            return "UNKNOWN"
        else:
            if 0 <= self.dynamic_index < len(self.vocab.dynamic_classes):
                return self.vocab.dynamic_classes[self.dynamic_index]
            return "UNKNOWN"

    def set_status(self, message: str, color: tuple[int, int, int] = (0, 255, 128)) -> None:
        """Update bottom feedback banner."""
        self.status_message = message
        self.status_color = color
        self.status_time = time.time()

    def next_label(self) -> None:
        """Advance to next label in vocabulary."""
        if self.mode == "STATIC":
            self.static_index = (self.static_index + 1) % len(self.vocab.static_classes)
        else:
            self.dynamic_index = (self.dynamic_index + 1) % len(self.vocab.dynamic_classes)
        self.set_status(f"Selected label: {self.current_label}", (255, 220, 100))

    def prev_label(self) -> None:
        """Switch to previous label in vocabulary."""
        if self.mode == "STATIC":
            self.static_index = (self.static_index - 1) % len(self.vocab.static_classes)
        else:
            self.dynamic_index = (self.dynamic_index - 1) % len(self.vocab.dynamic_classes)
        self.set_status(f"Selected label: {self.current_label}", (255, 220, 100))

    def toggle_mode(self) -> None:
        """Switch between STATIC and SEQUENCE collection modes."""
        self.mode = "SEQUENCE" if self.mode == "STATIC" else "STATIC"
        self.set_status(f"Switched mode to {self.mode} sign collection", (100, 200, 255))

    def trigger_capture(self, current_result: HandDetectionResult) -> None:
        """Trigger a sample capture based on current mode."""
        if self.mode == "STATIC":
            if not current_result.has_hands:
                self.set_status("No hand detected! Place hand in camera view.", (0, 0, 255))
                return
            try:
                receipt = self.collector.save_static_sample(self.current_label, current_result)
                self.set_status(
                    f"Saved {self.current_label} #{receipt['total_for_class']} ({receipt['sample_id'][-8:]})",
                    (0, 255, 128),
                )
            except Exception as e:
                self.set_status(f"Error saving: {e}", (0, 0, 255))

        elif self.mode == "SEQUENCE":
            if not self.is_recording_sequence and not self.is_counting_down:
                self.is_counting_down = True
                self.countdown_start_time = time.time()
                self.set_status("Get ready... Countdown started!", (0, 200, 255))

    def start_burst(self) -> None:
        """Start rapid continuous capture of static samples."""
        if self.mode != "STATIC":
            self.set_status("Burst capture is only available in STATIC mode.", (0, 165, 255))
            return
        self.is_bursting = True
        self.burst_collected = 0
        self.last_burst_time = 0.0
        self.set_status("Burst recording started...", (0, 255, 255))

    def render_hud(self, frame: np.ndarray, result: HandDetectionResult) -> np.ndarray:
        """Render rich dataset collector HUD over preview frame."""
        h, w = frame.shape[:2]

        # 1. Top Header Bar
        header_h = 50
        header_overlay = frame.copy()
        cv2.rectangle(header_overlay, (0, 0), (w, header_h), (20, 24, 30), -1)
        cv2.addWeighted(header_overlay, 0.80, frame, 0.20, 0, frame)

        # Title and Mode Indicator
        title = "SAMVAAD — DATASET COLLECTION SYSTEM"
        cv2.putText(frame, title, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        mode_badge = f"MODE: {self.mode}"
        mode_col = (0, 255, 128) if self.mode == "STATIC" else (100, 180, 255)
        cv2.rectangle(frame, (w - 220, 10), (w - 16, 40), (35, 40, 50), -1)
        cv2.rectangle(frame, (w - 220, 10), (w - 16, 40), mode_col, 1)
        cv2.putText(frame, mode_badge, (w - 205, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, mode_col, 1, cv2.LINE_AA)

        # 2. Main Active Label Card (Top Left)
        card_w = 340
        card_h = 130
        card_x = 16
        card_y = header_h + 12
        card_overlay = frame.copy()
        cv2.rectangle(card_overlay, (card_x, card_y), (card_x + card_w, card_y + card_h), (15, 18, 24), -1)
        cv2.addWeighted(card_overlay, 0.80, frame, 0.20, 0, frame)
        cv2.rectangle(frame, (card_x, card_y), (card_x + card_w, card_y + card_h), (60, 75, 95), 1)

        # Label Header
        count = self.collector.get_sample_count(self.current_label)
        target = self.vocab.samples_per_class_target
        idx_str = f"[{self.static_index + 1}/{len(self.vocab.static_classes)}]" if self.mode == "STATIC" else f"[{self.dynamic_index + 1}/{len(self.vocab.dynamic_classes)}]"

        cv2.putText(frame, f"CURRENT LABEL {idx_str}:", (card_x + 12, card_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 190, 205), 1, cv2.LINE_AA)
        cv2.putText(frame, self.current_label, (card_x + 12, card_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 255), 2, cv2.LINE_AA)

        # Progress bar
        cv2.putText(frame, f"Collected: {count} / {target} target", (card_x + 12, card_y + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 215, 230), 1, cv2.LINE_AA)
        progress = min(1.0, count / max(1, target))
        bar_w = card_w - 24
        bar_h = 10
        bx = card_x + 12
        by = card_y + 98
        cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), (40, 45, 55), -1)
        bar_fill = int(bar_w * progress)
        fill_col = (0, 255, 128) if progress >= 1.0 else (0, 200, 255)
        if bar_fill > 0:
            cv2.rectangle(frame, (bx, by), (bx + bar_fill, by + bar_h), fill_col, -1)

        # 3. Dynamic Visual Countdown / Recording Animation
        if self.is_counting_down:
            elapsed = time.time() - self.countdown_start_time
            remaining = self.countdown_duration - elapsed
            if remaining > 0:
                count_str = f"{int(remaining) + 1}"
                cv2.circle(frame, (w // 2, h // 2), 60, (0, 0, 0), -1)
                cv2.circle(frame, (w // 2, h // 2), 60, (0, 200, 255), 3)
                cv2.putText(frame, count_str, (w // 2 - 20, h // 2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 255), 4, cv2.LINE_AA)
            else:
                self.is_counting_down = False
                self.is_recording_sequence = True
                self.recorded_sequence.clear()
                self.set_status("● RECORDING SEQUENCE NOW...", (0, 0, 255))

        elif self.is_recording_sequence:
            rec_progress = len(self.recorded_sequence) / max(1, self.vocab.sequence_length_frames)
            rec_overlay = frame.copy()
            cv2.rectangle(rec_overlay, (w // 2 - 150, h // 2 - 40), (w // 2 + 150, h // 2 + 40), (0, 0, 80), -1)
            cv2.addWeighted(rec_overlay, 0.7, frame, 0.3, 0, frame)
            cv2.putText(frame, f"RECORDING: {len(self.recorded_sequence)}/{self.vocab.sequence_length_frames}", (w // 2 - 130, h // 2 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            # Progress bar
            rec_bar_w = 260
            cv2.rectangle(frame, (w // 2 - 130, h // 2 + 12), (w // 2 - 130 + rec_bar_w, h // 2 + 22), (30, 30, 30), -1)
            cv2.rectangle(frame, (w // 2 - 130, h // 2 + 12), (w // 2 - 130 + int(rec_bar_w * rec_progress), h // 2 + 22), (0, 0, 255), -1)

        # 4. Bottom Status & Controls Bar
        footer_h = 55
        footer_y = h - footer_h
        footer_overlay = frame.copy()
        cv2.rectangle(footer_overlay, (0, footer_y), (w, h), (20, 24, 30), -1)
        cv2.addWeighted(footer_overlay, 0.85, frame, 0.15, 0, frame)

        # Feedback banner
        cv2.putText(frame, f"STATUS: {self.status_message}", (16, footer_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, self.status_color, 1, cv2.LINE_AA)
        controls_text = "Hotkeys: [SPACE] Capture  |  [B] Burst (20x)  |  [N]/[P] Label  |  [TAB] Mode  |  [E] Export  |  [Q] Exit"
        cv2.putText(frame, controls_text, (16, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 190, 205), 1, cv2.LINE_AA)

        return frame

    def run(self) -> int:
        """Run main data collection event loop."""
        global _stop_requested

        signal.signal(signal.SIGINT, _signal_handler)
        signal.signal(signal.SIGTERM, _signal_handler)

        window_name = "Samvaad — Dataset Collection Studio"

        try:
            self.cam_manager.start()
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, self.settings.camera.width, self.settings.camera.height)

            logger.info("Dataset Collection application active.")

            while not _stop_requested:
                frame = self.cam_manager.read_frame()

                # Process hand detection
                detection_result = self.detector.process(frame)

                # Handle Dynamic Sequence accumulation
                if self.is_recording_sequence:
                    self.recorded_sequence.append(detection_result)
                    if len(self.recorded_sequence) >= self.vocab.sequence_length_frames:
                        self.is_recording_sequence = False
                        try:
                            receipt = self.collector.save_dynamic_sequence(
                                self.current_label, self.recorded_sequence
                            )
                            self.set_status(
                                f"Saved dynamic sequence '{self.current_label}' #{receipt['total_for_class']}!",
                                (0, 255, 128),
                            )
                        except Exception as e:
                            self.set_status(f"Sequence save error: {e}", (0, 0, 255))
                        self.recorded_sequence.clear()

                # Handle Burst Capture
                if self.is_bursting and self.mode == "STATIC":
                    t_now = time.time()
                    if t_now - self.last_burst_time >= 0.10:  # 100ms interval
                        if detection_result.has_hands:
                            self.collector.save_static_sample(self.current_label, detection_result)
                            self.burst_collected += 1
                            self.last_burst_time = t_now
                            self.set_status(
                                f"Burst capturing: {self.burst_collected}/{self.burst_target} samples...",
                                (0, 255, 255),
                            )
                            if self.burst_collected >= self.burst_target:
                                self.is_bursting = False
                                self.set_status(f"Burst complete! Added {self.burst_target} samples.", (0, 255, 128))
                        else:
                            self.set_status("Burst paused: Hand missing from view...", (0, 165, 255))

                # Visual overlay
                display_frame = frame.copy()
                if detection_result.has_hands:
                    self.visualizer.draw_results(display_frame, detection_result)

                display_frame = self.render_hud(display_frame, detection_result)
                cv2.imshow(window_name, display_frame)

                # Check Window Close
                try:
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    pass

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q"), 27):
                    logger.info("User requested exit.")
                    break
                elif key in (ord(" "), ord("r"), ord("R")):
                    self.trigger_capture(detection_result)
                elif key in (ord("b"), ord("B")):
                    self.start_burst()
                elif key in (ord("n"), ord("N"), 83):  # 'n' or Right Arrow
                    self.next_label()
                elif key in (ord("p"), ord("P"), 81):  # 'p' or Left Arrow
                    self.prev_label()
                elif key == 9:  # TAB key
                    self.toggle_mode()
                elif key in (ord("e"), ord("E")):
                    res = export_consolidated_dataset()
                    if res:
                        self.set_status(f"Exported! Train: {res.get('train_samples')}, Test: {res.get('test_samples')}", (0, 255, 128))
                    else:
                        self.set_status("No samples to export yet.", (0, 165, 255))
                elif key in (ord("m"), ord("M")):
                    self.cam_manager.config.mirror = not self.cam_manager.config.mirror
                    self.set_status(f"Mirror mode: {self.cam_manager.config.mirror}", (200, 200, 200))

            return 0

        except CameraUnavailableError as e:
            logger.error("Camera Error: %s", e)
            return 1
        except Exception as e:
            logger.exception("Unexpected error in data collection loop: %s", e)
            return 1
        finally:
            logger.info("Releasing resources...")
            self.detector.close()
            self.cam_manager.release()
            cv2.destroyAllWindows()
            logger.info("Data Collection application closed.")
