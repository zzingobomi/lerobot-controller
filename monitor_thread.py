from PyQt5.QtCore import QThread, pyqtSignal
from dynamixel_controller import DynamixelController


class MonitorThread(QThread):
    position_updated = pyqtSignal(dict)
    connection_lost = pyqtSignal()

    def __init__(self, controller: DynamixelController, interval_ms: int = 100):
        super().__init__()
        self.controller = controller
        self.interval_ms = interval_ms
        self._running = False
        self._fail_count = 0
        self._max_fails = 5  # 연속 실패 5회 시 연결 끊김으로 판단

    def run(self):
        self._running = True
        self._fail_count = 0

        while self._running:
            angles = self.controller.read_all_positions()

            if angles is not None:
                self._fail_count = 0
                self.position_updated.emit(angles)
            else:
                self._fail_count += 1
                if self._fail_count >= self._max_fails:
                    self.connection_lost.emit()
                    self._running = False
                    break

            self.msleep(self.interval_ms)

    def stop(self):
        self._running = False
        self.wait()
