import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal, QMutex, QMutexLocker

from calibration_manager import CalibrationManager


class CalibWorker(QThread):
    result_ready = pyqtSignal(np.ndarray, bool)

    def __init__(self, calib_manager: CalibrationManager, parent=None):
        super().__init__(parent)
        self._calib = calib_manager
        self._mutex = QMutex()
        self._frame = None
        self._running = False

    def start_worker(self):
        self._running = True
        self.start()

    def stop_worker(self):
        self._running = False
        self.wait(2000)

    def push_frame(self, bgr: np.ndarray):
        with QMutexLocker(self._mutex):
            self._frame = bgr.copy()

    def run(self):
        while self._running:
            with QMutexLocker(self._mutex):
                frame = self._frame
                self._frame = None

            if frame is None:
                self.msleep(10)
                continue

            overlay, found = self._calib.detect_corners(frame)
            self.result_ready.emit(overlay, found)
