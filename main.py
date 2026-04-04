import sys
import serial.tools.list_ports

from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QMainWindow,
    QPushButton,
    QSlider,
    QSpinBox,
    QLabel,
)
from PyQt5.QtCore import QThread, pyqtSignal


from gui import Ui_MainWindow
from dynamixel_controller import DynamixelController
from monitor_thread import MonitorThread

# ── 색상 ───────────────────────────────────────────────────────────────
BG = "#0d1117"
PANEL = "#161b22"
CARD = "#21262d"
BORDER = "#30363d"
ACCENT = "#f78166"
GREEN = "#3fb950"
CYAN = "#79c0ff"
YELLOW = "#d29922"
TEXT = "#e6edf3"
TEXT_DIM = "#8b949e"

STYLE = f"""
* {{
    font-family: 'Segoe UI', 'Malgun Gothic', sans-serif;
    font-size: 13px;
    color: {TEXT};
}}
QMainWindow, QWidget {{ background-color: {BG}; }}
QGroupBox {{
    background-color: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
    margin-top: 14px;
    padding: 10px 8px 8px 8px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px; padding: 0 6px;
    color: {TEXT_DIM}; font-size: 11px; font-weight: bold; letter-spacing: 1px;
}}
QPushButton {{
    background-color: {CARD}; color: {TEXT};
    border: 1px solid {BORDER}; border-radius: 6px; padding: 6px 14px;
}}
QPushButton:hover    {{ background-color: #30363d; border-color: {CYAN}; }}
QPushButton:pressed  {{ background-color: {CYAN}; color: #000; }}
QPushButton:disabled {{ color: {TEXT_DIM}; background-color: #0d1117; }}

QPushButton#btnConnect       {{ background:{ACCENT}; color:#000; font-weight:bold; border:none; }}
QPushButton#btnConnect:hover  {{ background:#ff9580; }}
QPushButton#btnGoAll          {{ background:{GREEN}; color:#000; font-weight:bold; border:none; }}
QPushButton#btnGoAll:hover    {{ background:#56d364; }}
QPushButton#btnHome           {{ color:{GREEN}; border:1px solid {GREEN}; font-weight:bold; }}
QPushButton#btnHome:hover     {{ background:{GREEN}; color:#000; }}
QPushButton#btnTorqueOff      {{ color:{YELLOW}; border:1px solid {YELLOW}; font-weight:bold; }}
QPushButton#btnTorqueOff:hover {{ background:{YELLOW}; color:#000; }}
QPushButton#btnTorqueOn       {{ color:{GREEN}; border:1px solid {GREEN}; font-weight:bold; }}
QPushButton#btnTorqueOn:hover  {{ background:{GREEN}; color:#000; }}

QPushButton#btnGoJ1, QPushButton#btnGoJ2, QPushButton#btnGoJ3,
QPushButton#btnGoJ4, QPushButton#btnGoJ5, QPushButton#btnGoJ6 {{
    color:{GREEN}; border:1px solid {GREEN}; font-weight:bold; padding:4px;
}}
QPushButton#btnGoJ1:hover, QPushButton#btnGoJ2:hover, QPushButton#btnGoJ3:hover,
QPushButton#btnGoJ4:hover, QPushButton#btnGoJ5:hover, QPushButton#btnGoJ6:hover {{
    background:{GREEN}; color:#000;
}}

QSlider::groove:horizontal {{ height:6px; background:{BORDER}; border-radius:3px; }}
QSlider::handle:horizontal {{
    background:{CYAN}; width:16px; height:16px;
    margin:-5px 0; border-radius:8px; border:2px solid {BG};
}}
QSlider::sub-page:horizontal {{ background:{CYAN}; border-radius:3px; }}
QSlider:disabled::handle:horizontal {{ background:{BORDER}; }}

QDoubleSpinBox, QComboBox {{
    background-color:{CARD}; border:1px solid {BORDER};
    border-radius:6px; padding:4px 8px;
}}
QDoubleSpinBox:focus, QComboBox:focus {{ border-color:{CYAN}; }}
QDoubleSpinBox:disabled {{ color:{TEXT_DIM}; background:#0d1117; }}
QComboBox::drop-down {{ border:none; width:20px; }}
QComboBox QAbstractItemView {{ background:{PANEL}; selection-background-color:{CARD}; }}

QCheckBox {{ color:{TEXT_DIM}; spacing:6px; }}
QCheckBox::indicator {{
    width:16px; height:16px;
    border:1px solid {BORDER}; border-radius:4px; background:{CARD};
}}
QCheckBox::indicator:checked {{ background:{CYAN}; border-color:{CYAN}; }}

QLabel#lblTitle {{
    color:{ACCENT}; font-size:18px; font-weight:bold; letter-spacing:3px;
}}
QLabel#lblNumJ1, QLabel#lblNumJ2, QLabel#lblNumJ3,
QLabel#lblNumJ4, QLabel#lblNumJ5, QLabel#lblNumJ6 {{
    color:{CYAN}; font-size:15px; font-weight:bold;
}}
QLabel#lblModelJ1, QLabel#lblModelJ2, QLabel#lblModelJ3,
QLabel#lblModelJ4, QLabel#lblModelJ5, QLabel#lblModelJ6 {{
    color:{TEXT_DIM}; font-size:11px;
    border:1px solid {BORDER}; border-radius:4px; padding:2px; background:{CARD};
}}
QLabel#lblMinJ1, QLabel#lblMinJ2, QLabel#lblMinJ3,
QLabel#lblMinJ4, QLabel#lblMinJ5, QLabel#lblMinJ6,
QLabel#lblMaxJ1, QLabel#lblMaxJ2, QLabel#lblMaxJ3,
QLabel#lblMaxJ4, QLabel#lblMaxJ5, QLabel#lblMaxJ6,
QLabel#hdrId, QLabel#hdrModel, QLabel#hdrMin, QLabel#hdrSlider,
QLabel#hdrMax, QLabel#hdrTarget, QLabel#hdrCurrent, QLabel#hdrGo {{
    color:{TEXT_DIM}; font-size:11px; font-weight:bold;
}}
QLabel#lblCurJ1, QLabel#lblCurJ2, QLabel#lblCurJ3,
QLabel#lblCurJ4, QLabel#lblCurJ5, QLabel#lblCurJ6 {{
    font-size:13px; font-weight:bold;
    background:{BG}; border:1px solid {BORDER}; border-radius:5px; padding:3px;
}}
QStatusBar {{
    background:{PANEL}; color:{TEXT_DIM};
    font-size:11px; border-top:1px solid {BORDER}; padding:2px 8px;
}}
"""


# ── 연결 스레드 ────────────────────────────────────────────────────────
class ConnectThread(QThread):
    done = pyqtSignal(bool, str)

    def __init__(self, controller: DynamixelController):
        super().__init__()
        self.controller = controller

    def run(self):
        ok, msg = self.controller.connect()
        if not ok:
            self.done.emit(False, msg)
            return
        ok2, msg2 = self.controller.initialize_motors()
        self.done.emit(ok2, msg2 if not ok2 else "OK")


# ── 관절 위젯 이름 매핑 ────────────────────────────────────────────────
JOINT_WIDGETS = {
    1: {"slider": "sliderJ1", "spin": "spinJ1", "cur": "lblCurJ1", "go": "btnGoJ1"},
    2: {"slider": "sliderJ2", "spin": "spinJ2", "cur": "lblCurJ2", "go": "btnGoJ2"},
    3: {"slider": "sliderJ3", "spin": "spinJ3", "cur": "lblCurJ3", "go": "btnGoJ3"},
    4: {"slider": "sliderJ4", "spin": "spinJ4", "cur": "lblCurJ4", "go": "btnGoJ4"},
    5: {"slider": "sliderJ5", "spin": "spinJ5", "cur": "lblCurJ5", "go": "btnGoJ5"},
    6: {"slider": "sliderJ6", "spin": "spinJ6", "cur": "lblCurJ6", "go": "btnGoJ6"},
}


# ── 메인 윈도우 ────────────────────────────────────────────────────────
class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        self.controller: DynamixelController | None = None
        self.monitor: MonitorThread | None = None
        self._conn_thread: ConnectThread | None = None
        self._torque_on = False
        self._block = {
            jn: False for jn in JOINT_WIDGETS
        }  # 슬라이더/스핀박스 상호 업데이트 시그널 차단용

        self._connect_signals()
        self.setStyleSheet(STYLE)
        self._refresh_ports()
        self._set_connected(False)

    # ── 헬퍼: ui 위젯 접근 ───────────────────────────────────────────
    def _slider(self, jn: int) -> QSlider:
        return getattr(self.ui, JOINT_WIDGETS[jn]["slider"])

    def _spin(self, jn: int) -> QSpinBox:
        return getattr(self.ui, JOINT_WIDGETS[jn]["spin"])

    def _cur_lbl(self, jn: int) -> QLabel:
        return getattr(self.ui, JOINT_WIDGETS[jn]["cur"])

    def _get_angle(self, jn: int) -> float:
        return self._spin(jn).value()

    # ── 시그널 연결 ──────────────────────────────────────────────────
    def _connect_signals(self):
        self.ui.btnRefresh.clicked.connect(self._refresh_ports)
        self.ui.btnConnect.clicked.connect(self._toggle_connect)
        self.ui.btnTorque.clicked.connect(self._toggle_torque)

        for jn in JOINT_WIDGETS:
            self._slider(jn).valueChanged.connect(lambda v, n=jn: self._on_slider(n, v))
            self._spin(jn).valueChanged.connect(lambda v, n=jn: self._on_spin(n, v))
            getattr(self.ui, JOINT_WIDGETS[jn]["go"]).clicked.connect(
                lambda _, n=jn: self._move_single(n, self._get_angle(n))
            )

    # ── 슬라이더 / 스핀박스 동기화 ──────────────────────────────────
    def _on_slider(self, jn: int, val: int):
        if self._block[jn]:
            return
        self._block[jn] = True
        self._spin(jn).setValue(val / 10.0)
        self._block[jn] = False

    def _on_spin(self, jn: int, val: int):
        if self._block[jn]:
            return
        self._block[jn] = True
        self._slider(jn).setValue(int(val * 10))
        self._block[jn] = False

    # ── 연결 ─────────────────────────────────────────────────────────
    def _refresh_ports(self):
        self.ui.comboPort.clear()
        ports = serial.tools.list_ports.comports()
        port_names = [p.device for p in ports]
        self.ui.comboPort.addItems(port_names or ["(없음)"])

        # Dynamixel / USB 장치 자동 선택
        for p in ports:
            if "USB" in p.description or "Dynamixel" in p.description:
                self.ui.comboPort.setCurrentText(p.device)
                return

        if port_names:
            self.ui.comboPort.setCurrentIndex(0)

    def _toggle_connect(self):
        if self.controller and self.controller.connected:
            self._disconnect()
        else:
            self._connect()

    def _connect(self):
        port = self.ui.comboPort.currentText()
        baud = int(self.ui.comboBaud.currentText())

        self.ui.btnConnect.setEnabled(False)
        self.ui.btnConnect.setText("연결 중...")
        self.statusBar().showMessage(f"⏳ {port} 연결 중...")

        self.controller = DynamixelController(port, baud)
        self._conn_thread = ConnectThread(self.controller)
        self._conn_thread.done.connect(self._on_connect_done)
        self._conn_thread.start()

    def _on_connect_done(self, ok: bool, msg: str):
        self.ui.btnConnect.setEnabled(True)
        if not ok:
            self.controller = None
            self.ui.btnConnect.setText("CONNECT")
            self.statusBar().showMessage(f"❌ 연결 실패: {msg}")
            return

        self._torque_on = True
        self.monitor = MonitorThread(self.controller, 100)
        self.monitor.position_updated.connect(self._on_positions)
        self.monitor.connection_lost.connect(self._on_conn_lost)
        self.monitor.start()
        self._set_connected(True)
        self.statusBar().showMessage(
            f"✔ 연결됨: {self.ui.comboPort.currentText()} @ {self.ui.comboBaud.currentText()} bps"
        )

    def _disconnect(self):
        if self.controller:
            self.controller.disconnect()
            self.controller = None
        self._torque_on = False
        self._set_connected(False)
        self.statusBar().showMessage("연결 해제됨.")

    def _set_connected(self, on: bool):
        self.ui.btnConnect.setText("DISCONNECT" if on else "CONNECT")
        self._update_state_label(on)

    def _update_state_label(self, on: bool):
        if on:
            self.ui.lblState.setText("● CONNECTED")
            self.ui.lblState.setStyleSheet(
                f"color:{GREEN}; font-size:13px; font-weight:bold;"
                f"background:#0d2118; border:1px solid {GREEN}; border-radius:6px; padding:4px 10px;"
            )
        else:
            self.ui.lblState.setText("● DISCONNECTED")
            self.ui.lblState.setStyleSheet(
                f"color:{ACCENT}; font-size:13px; font-weight:bold;"
                f"background:#1a0d0d; border:1px solid {ACCENT}; border-radius:6px; padding:4px 10px;"
            )

    # ── 모터 제어 ─────────────────────────────────────────────────────
    def _move_single(self, jn: int, angle: float):
        if self.controller:
            self.controller.write_single_position(jn, angle)

    def _move_all(self):
        if not self.controller:
            return
        angles = {jn: self._get_angle(jn) for jn in JOINT_WIDGETS}
        ok, msg = self.controller.write_positions(angles)
        self.statusBar().showMessage("✔ GO ALL" if ok else f"❌ {msg}")

    def _toggle_torque(self):
        if not self.controller:
            return
        if self._torque_on:
            self.controller.torque_all_off()
            self._torque_on = False
            self.ui.btnTorque.setText("✔  TORQUE ON")
            self.ui.btnTorque.setObjectName("btnTorqueOn")
            self.statusBar().showMessage(
                "⚠ 토크 OFF — 모터를 손으로 움직일 수 있습니다."
            )
        else:
            self.controller.torque_all_on()
            self._torque_on = True
            self.ui.btnTorque.setText("⚠  TORQUE OFF")
            self.ui.btnTorque.setObjectName("btnTorqueOff")
            self.statusBar().showMessage("✔ 토크 ON")

    # ── 위치 업데이트 ─────────────────────────────────────────────────
    def _on_positions(self, angles: dict):
        for jn, angle in angles.items():
            if jn not in JOINT_WIDGETS:
                continue
            lbl = self._cur_lbl(jn)
            if angle is None:
                lbl.setText("ERR")
                color = ACCENT
            else:
                lbl.setText(f"{angle:+.1f}°")
                color = YELLOW if abs(angle - self._get_angle(jn)) > 3.0 else GREEN
            lbl.setStyleSheet(
                f"color:{color}; font-size:13px; font-weight:bold;"
                f"background:{BG}; border:1px solid {BORDER}; border-radius:5px; padding:3px;"
            )

    def _on_conn_lost(self):
        self.statusBar().showMessage("⚠ 연결이 끊어졌습니다!")
        self._set_connected(False)
        self.monitor = None
        self.controller = None


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())
