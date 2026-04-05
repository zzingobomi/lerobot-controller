import time
import cv2
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage


class CameraThread(QThread):
    frame_ready = pyqtSignal(QImage)
    fps_updated = pyqtSignal(float)
    error = pyqtSignal(str)

    def __init__(self, cam_index: int = 0, parent=None):
        super().__init__(parent)
        self.cam_index = cam_index
        self._running = False
        self._cap: cv2.VideoCapture | None = None

    def start_camera(self, cam_index: int | None = None):
        if cam_index is not None:
            self.cam_index = cam_index
        self._running = True
        self.start()

    def stop_camera(self):
        self._running = False
        self.wait(2000)

    def capture_frame(self) -> cv2.typing.MatLike | None:
        if self._cap and self._cap.isOpened():
            ret, frame = self._cap.read()
            return frame if ret else None
        return None

    def run(self):
        self._cap = cv2.VideoCapture(self.cam_index)
        if not self._cap.isOpened():
            self.error.emit(f"카메라 인덱스 {self.cam_index} 열기 실패")
            return

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        frame_count = 0
        fps_timer = time.time()

        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                self.error.emit("프레임 읽기 실패 — 카메라 연결을 확인하세요.")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            self.frame_ready.emit(qimg)

            # FPS 계산
            frame_count += 1
            now = time.time()
            elapsed = now - fps_timer
            if elapsed >= 1.0:
                self.fps_updated.emit(frame_count / elapsed)
                frame_count = 0
                fps_timer = now

        if self._cap:
            self._cap.release()
            self._cap = None
