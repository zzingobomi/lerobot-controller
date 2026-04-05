import sys
import json
import os
import serial.tools.list_ports

from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QMessageBox,
    QSlider,
    QDoubleSpinBox,
    QLabel,
    QPushButton,
    QGridLayout,
    QWidget,
    QFrame,
)
from PyQt5.QtCore import QThread, QTimer, pyqtSignal, Qt
from PyQt5.QtGui import QCloseEvent, QPixmap, QImage

from gui import Ui_MainWindow
from dynamixel_controller import DynamixelController, JOINT_CONFIG
from monitor_thread import MonitorThread
from camera_thread import CameraThread

# ── One Dark palette ───────────────────────────────────────────────────
BG = "#111318"
PANEL = "#1c1f26"
CARD = "#252932"
BORDER = "#2e3340"
ACCENT = "#e06c75"
GREEN = "#98c379"
CYAN = "#61afef"
YELLOW = "#e5c07b"
TEXT = "#abb2bf"
DIM = "#4b5263"

HOME_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "home_positions.json"
)

STYLE = f"""
* {{ font-family: 'Segoe UI', 'Malgun Gothic', sans-serif; font-size: 13px; color: {TEXT}; }}
QMainWindow, QWidget {{ background-color: {BG}; }}

QGroupBox {{
    background-color: {PANEL}; border: 1px solid {BORDER};
    border-radius: 6px; margin-top: 10px;
}}
QGroupBox::title {{
    subcontrol-origin: margin; left: 10px; padding: 0 4px;
    color: {DIM}; font-size: 10px; font-weight: bold; letter-spacing: 1.5px;
}}

QPushButton {{
    background: {CARD}; color: {TEXT};
    border: 1px solid {BORDER}; border-radius: 5px;
    padding: 4px 12px; min-height: 26px;
}}
QPushButton:hover    {{ background: #2e3340; border-color: {CYAN}; }}
QPushButton:pressed  {{ background: {CYAN}; color: {BG}; }}
QPushButton:disabled {{ color: {DIM}; background: {BG}; border-color: {BORDER}; }}

QPushButton#btnConnect      {{ background: {ACCENT}; color: {BG}; font-weight: bold; border: none; }}
QPushButton#btnConnect:hover {{ background: #e88892; }}
QPushButton#btnGoAll        {{ color: {GREEN}; }}
QPushButton#btnGoAll:hover   {{ background: {GREEN}; color: {BG}; border-color: {GREEN}; }}
QPushButton#btnHome         {{ color: {GREEN}; }}
QPushButton#btnHome:hover    {{ background: {GREEN}; color: {BG}; border-color: {GREEN}; }}
QPushButton#btnSetHome      {{ color: {YELLOW}; }}
QPushButton#btnSetHome:hover {{ background: {YELLOW}; color: {BG}; border-color: {YELLOW}; }}

QPushButton#btnGoJ1, QPushButton#btnGoJ2, QPushButton#btnGoJ3,
QPushButton#btnGoJ4, QPushButton#btnGoJ5, QPushButton#btnGoJ6 {{
    color: {CYAN}; padding: 3px 6px; min-height: 22px;
}}
QPushButton#btnGoJ1:hover, QPushButton#btnGoJ2:hover, QPushButton#btnGoJ3:hover,
QPushButton#btnGoJ4:hover, QPushButton#btnGoJ5:hover, QPushButton#btnGoJ6:hover {{
    background: {CYAN}; color: {BG}; border-color: {CYAN};
}}

QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {CYAN}; width: 13px; height: 13px; margin: -5px 0; border-radius: 7px;
}}
QSlider::sub-page:horizontal {{ background: #2d4a6e; border-radius: 2px; }}
QSlider:disabled::handle:horizontal {{ background: {BORDER}; }}

QDoubleSpinBox, QComboBox {{
    background: {CARD}; border: 1px solid {BORDER};
    border-radius: 5px; padding: 3px 6px;
}}
QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {CYAN}; }}
QDoubleSpinBox:disabled {{ color: {DIM}; background: {BG}; }}
QComboBox::drop-down {{ border: none; width: 16px; }}
QComboBox QAbstractItemView {{ background: {PANEL}; selection-background-color: {CARD}; }}

QCheckBox {{ color: {DIM}; spacing: 5px; }}
QCheckBox::indicator {{
    width: 14px; height: 14px; border: 1px solid {BORDER}; border-radius: 3px; background: {CARD};
}}
QCheckBox::indicator:checked {{ background: {CYAN}; border-color: {CYAN}; }}

QLabel#lblTitle {{ color: {TEXT}; font-size: 14px; font-weight: bold; letter-spacing: 2px; }}

QStatusBar {{
    background: {PANEL}; color: {DIM}; font-size: 11px;
    border-top: 1px solid {BORDER}; padding: 2px 8px;
}}
"""

_TORQUE_OFF_STYLE = (
    f"color:{YELLOW}; background:{CARD}; border:1px solid {BORDER}; "
    f"border-radius:5px; padding:4px 12px; min-height:26px;"
)
_TORQUE_ON_STYLE = (
    f"color:{GREEN}; background:{CARD}; border:1px solid {BORDER}; "
    f"border-radius:5px; padding:4px 12px; min-height:26px;"
)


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
        self._block = {jn: False for jn in JOINT_CONFIG}

        self._cam_thread: CameraThread | None = None
        self._last_frame = None

        # 관절별 debounce 타이머 (실시간 제어용)
        self._timers: dict[int, QTimer] = {}
        for jn in JOINT_CONFIG:
            t = QTimer()
            t.setSingleShot(True)
            t.setInterval(50)
            t.timeout.connect(lambda n=jn: self._send_rt(n))
            self._timers[jn] = t

        self._sliders: dict[int, QSlider] = {}
        self._spins: dict[int, QDoubleSpinBox] = {}
        self._cur_lbls: dict[int, QLabel] = {}

        self._home_positions = self._load_home()

        self._build_joint_grid()
        self._init_camera()
        self._connect_signals()
        self.setStyleSheet(STYLE)
        self._refresh_ports()
        self._set_connected(False)

    # ── 카메라 초기화 ─────────────────────────────────────────────────
    def _init_camera(self):
        self.ui.lblCamView.setStyleSheet(
            f"background:{BG}; border:1px solid {BORDER}; border-radius:4px; color:{DIM};"
        )
        self.ui.lblCamStatus.setStyleSheet(f"color:{ACCENT}; font-size:11px;")
        self.ui.lblFps.setStyleSheet(f"color:{DIM}; font-size:11px;")

        self.ui.btnCamOpen.clicked.connect(self._cam_open)
        self.ui.btnCamClose.clicked.connect(self._cam_close)
        self.ui.btnCapture.clicked.connect(self._cam_capture)

    # ── Home 저장/불러오기 ────────────────────────────────────────────
    def _load_home(self) -> dict[int, float]:
        if os.path.exists(HOME_FILE):
            try:
                with open(HOME_FILE) as f:
                    return {int(k): float(v) for k, v in json.load(f).items()}
            except Exception:
                pass
        return {jn: 0.0 for jn in JOINT_CONFIG}

    def _save_home(self):
        try:
            with open(HOME_FILE, "w") as f:
                json.dump(
                    {str(k): v for k, v in self._home_positions.items()}, f, indent=2
                )
        except Exception as e:
            self.statusBar().showMessage(f"❌ Home 저장 실패: {e}")

    # ── Joint 그리드 ─────────────────────────────────────────────────
    def _build_joint_grid(self):
        grid = QGridLayout()
        grid.setSpacing(5)
        grid.setContentsMargins(4, 2, 4, 4)

        # 0:ID  1:Model  2:Min  3:Slider  4:Max  5:Target  6:Current  7:GO
        grid.setColumnMinimumWidth(0, 32)  # ID
        grid.setColumnMinimumWidth(1, 60)  # Model
        grid.setColumnMinimumWidth(2, 38)  # Min
        grid.setColumnStretch(3, 1)  # Slider
        grid.setColumnMinimumWidth(4, 38)  # Max
        grid.setColumnMinimumWidth(5, 88)  # Target spinbox
        grid.setColumnMinimumWidth(6, 80)  # Current label
        grid.setColumnMinimumWidth(7, 38)  # GO button

        def _hdr(text, align=Qt.AlignmentFlag.AlignCenter) -> QLabel:
            lbl = QLabel(text)
            lbl.setAlignment(align)
            lbl.setStyleSheet(
                f"color:{DIM}; font-size:10px; font-weight:bold; letter-spacing:0.5px;"
            )
            return lbl

        # 헤더 행
        grid.addWidget(_hdr("ID"), 0, 0)
        grid.addWidget(_hdr("MODEL"), 0, 1)
        grid.addWidget(
            _hdr("MIN", Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            0,
            2,
        )
        grid.addWidget(_hdr("── POSITION ──"), 0, 3)
        grid.addWidget(
            _hdr("MAX", Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            0,
            4,
        )
        grid.addWidget(_hdr("TARGET"), 0, 5)
        grid.addWidget(_hdr("CURRENT"), 0, 6)
        grid.addWidget(QLabel(""), 0, 7)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet(f"color:{BORDER}; margin:0px;")
        grid.addWidget(sep, 1, 0, 1, 8)

        # 관절 행
        for jn, cfg in JOINT_CONFIG.items():
            row = jn + 1

            # ID
            id_lbl = QLabel(f"J{jn}")
            id_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            id_lbl.setStyleSheet(f"color:{CYAN}; font-weight:bold; font-size:14px;")
            grid.addWidget(id_lbl, row, 0)

            # Model
            model_lbl = QLabel(cfg["model"])
            model_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            model_lbl.setStyleSheet(
                f"color:{DIM}; font-size:11px; "
                f"border:1px solid {BORDER}; border-radius:3px; "
                f"padding:1px 4px; background:{CARD};"
            )
            grid.addWidget(model_lbl, row, 1)

            # Min label
            min_lbl = QLabel(f"{cfg['min_angle']:.0f}°")
            min_lbl.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            min_lbl.setStyleSheet(f"color:{DIM}; font-size:11px;")
            grid.addWidget(min_lbl, row, 2)

            # Slider
            slider = QSlider(Qt.Horizontal)
            slider.setMinimum(int(cfg["min_angle"] * 10))
            slider.setMaximum(int(cfg["max_angle"] * 10))
            slider.setValue(0)
            self._sliders[jn] = slider
            grid.addWidget(slider, row, 3)

            # Max label
            max_lbl = QLabel(f"{cfg['max_angle']:.0f}°")
            max_lbl.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
            max_lbl.setStyleSheet(f"color:{DIM}; font-size:11px;")
            grid.addWidget(max_lbl, row, 4)

            # Target spinbox
            spin = QDoubleSpinBox()
            spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
            spin.setSuffix("°")
            spin.setDecimals(1)
            spin.setMinimum(cfg["min_angle"])
            spin.setMaximum(cfg["max_angle"])
            spin.setSingleStep(1.0)
            self._spins[jn] = spin
            grid.addWidget(spin, row, 5)

            # Current label
            cur_lbl = QLabel("--.-°")
            cur_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cur_lbl.setObjectName(f"lblCurJ{jn}")
            cur_lbl.setStyleSheet(
                f"font-size:13px; font-weight:bold; background:{BG}; "
                f"border:1px solid {BORDER}; border-radius:4px; padding:2px 6px;"
            )
            self._cur_lbls[jn] = cur_lbl
            grid.addWidget(cur_lbl, row, 6)

            # GO button
            go_btn = QPushButton("GO")
            go_btn.setObjectName(f"btnGoJ{jn}")
            go_btn.setFixedWidth(38)
            go_btn.clicked.connect(
                lambda _, n=jn: self._move_single(n, self._spins[n].value())
            )
            grid.addWidget(go_btn, row, 7)

        container = QWidget()
        container.setLayout(grid)
        self.ui.jointsLayout.addWidget(container)

    # ── 시그널 연결 ──────────────────────────────────────────────────
    def _connect_signals(self):
        self.ui.btnRefresh.clicked.connect(self._refresh_ports)
        self.ui.btnConnect.clicked.connect(self._toggle_connect)
        self.ui.btnTorque.clicked.connect(self._toggle_torque)
        self.ui.btnGoAll.clicked.connect(self._move_all)
        self.ui.btnHome.clicked.connect(self._go_home)
        self.ui.btnSetHome.clicked.connect(self._set_home)
        self.ui.chkLive.stateChanged.connect(self._on_live_changed)

        for jn in JOINT_CONFIG:
            self._sliders[jn].valueChanged.connect(
                lambda v, n=jn: self._on_slider(n, v)
            )
            self._spins[jn].valueChanged.connect(lambda v, n=jn: self._on_spin(n, v))

    # ── 슬라이더 / 스핀박스 동기화 ──────────────────────────────────
    def _on_slider(self, jn: int, val: int):
        if self._block[jn]:
            return
        self._block[jn] = True
        self._spins[jn].setValue(val / 10.0)
        self._block[jn] = False
        if self.ui.chkLive.isChecked():
            self._timers[jn].start()

    def _on_spin(self, jn: int, val: float):
        if self._block[jn]:
            return
        self._block[jn] = True
        self._sliders[jn].setValue(int(val * 10))
        self._block[jn] = False
        if self.ui.chkLive.isChecked():
            self._timers[jn].start()

    def _send_rt(self, jn: int):
        self._move_single(jn, self._spins[jn].value())

    # ── 연결 ─────────────────────────────────────────────────────────
    def _refresh_ports(self):
        self.ui.comboPort.clear()
        ports = serial.tools.list_ports.comports()
        names = [p.device for p in ports]
        self.ui.comboPort.addItems(names or ["(없음)"])
        for p in ports:
            if "USB" in p.description or "Dynamixel" in p.description:
                self.ui.comboPort.setCurrentText(p.device)
                return
        if names:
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
        if self.monitor:
            self.monitor.quit()
            self.monitor.wait(500)
            self.monitor = None
        if self.controller:
            self.controller.disconnect()
            self.controller = None
        self._torque_on = False
        self._set_connected(False)
        self.statusBar().showMessage("연결 해제됨.")

    def _set_connected(self, on: bool):
        self.ui.btnConnect.setText("DISCONNECT" if on else "CONNECT")
        if on:
            self.ui.lblState.setText("● CONNECTED")
            self.ui.lblState.setStyleSheet(
                f"color:{GREEN}; font-size:11px; font-weight:bold; "
                f"background:#0e1f15; border:1px solid {GREEN}; border-radius:4px; padding:3px 10px;"
            )
        else:
            self.ui.lblState.setText("● DISCONNECTED")
            self.ui.lblState.setStyleSheet(
                f"color:{ACCENT}; font-size:11px; font-weight:bold; "
                f"background:#1f0e0e; border:1px solid {ACCENT}; border-radius:4px; padding:3px 10px;"
            )

    # ── 모터 제어 ─────────────────────────────────────────────────────
    def _move_single(self, jn: int, angle: float):
        if self.controller:
            self.controller.write_single_position(jn, angle)

    def _move_all(self):
        if not self.controller:
            return
        angles = {jn: self._spins[jn].value() for jn in JOINT_CONFIG}
        ok, msg = self.controller.write_positions(angles)
        self.statusBar().showMessage("✔ GO ALL" if ok else f"❌ {msg}")

    def _go_home(self):
        if not self.controller:
            return
        if not self._torque_on:
            QMessageBox.warning(self, "경고", "토크가 꺼져 있습니다.")
            return

        for jn, angle in self._home_positions.items():
            self._spins[jn].setValue(angle)
        ok, msg = self.controller.write_positions(self._home_positions)
        self.statusBar().showMessage("✔ HOME으로 이동" if ok else f"❌ {msg}")

    def _set_home(self):
        if not self.controller:
            return
        angles = self.controller.read_all_positions()
        if angles is None:
            self.statusBar().showMessage("❌ 현재 위치 읽기 실패")
            return
        self._home_positions = {jn: a for jn, a in angles.items() if a is not None}
        self._save_home()
        summary = "  ".join(
            f"J{jn}: {a:+.1f}°" for jn, a in self._home_positions.items()
        )
        self.statusBar().showMessage(f"📍 HOME 저장됨  —  {summary}")

    def _toggle_torque(self):
        if not self.controller:
            return
        if self._torque_on:
            self.controller.torque_all_off()
            self._torque_on = False
            self.ui.btnTorque.setText("✔  TORQUE ON")
            self.ui.btnTorque.setStyleSheet(_TORQUE_ON_STYLE)
            self.statusBar().showMessage(
                "⚠ 토크 OFF — 모터를 손으로 움직일 수 있습니다."
            )
        else:
            self.controller.torque_all_on()
            self._torque_on = True
            self.ui.btnTorque.setText("⚠  TORQUE OFF")
            self.ui.btnTorque.setStyleSheet(_TORQUE_OFF_STYLE)
            self.statusBar().showMessage("✔ 토크 ON")

    def _on_live_changed(self, state: int):
        if state != Qt.CheckState.Checked:
            for t in self._timers.values():
                t.stop()

    # ── 위치 업데이트 ─────────────────────────────────────────────────
    def _on_positions(self, angles: dict):
        for jn, angle in angles.items():
            if jn not in self._cur_lbls:
                continue
            lbl = self._cur_lbls[jn]
            if angle is None:
                lbl.setText("ERR")
                color = ACCENT
            else:
                lbl.setText(f"{angle:+.1f}°")
                color = YELLOW if abs(angle - self._spins[jn].value()) > 3.0 else GREEN
            lbl.setStyleSheet(
                f"color:{color}; font-size:13px; font-weight:bold; "
                f"background:{BG}; border:1px solid {BORDER}; border-radius:4px; padding:2px 6px;"
            )

    def _on_conn_lost(self):
        self.statusBar().showMessage("⚠ 연결이 끊어졌습니다!")
        self._set_connected(False)
        self.monitor = None
        self.controller = None

    # ── Camera ──────────────────────────────────────────────────
    def _cam_open(self):
        idx = self.ui.spinCamIndex.value()
        if self._cam_thread and self._cam_thread.isRunning():
            self._cam_close()

        self._cam_thread = CameraThread(idx)
        self._cam_thread.frame_ready.connect(self._on_frame)
        self._cam_thread.fps_updated.connect(self._on_fps)
        self._cam_thread.error.connect(self._on_cam_error)
        self._cam_thread.start_camera()

        self.ui.btnCamOpen.setEnabled(False)
        self.ui.btnCamClose.setEnabled(True)
        self.ui.btnCapture.setEnabled(True)
        self.ui.lblCamStatus.setText("● Live")
        self.ui.lblCamStatus.setStyleSheet(f"color:{GREEN}; font-size:11px;")
        self.statusBar().showMessage(f"📷 카메라 {idx} 열기 시도 중...")

    def _cam_close(self):
        if self._cam_thread:
            self._cam_thread.stop_camera()
            self._cam_thread = None

        self.ui.lblCamView.clear()
        self.ui.lblCamView.setText("No Signal")
        self.ui.btnCamOpen.setEnabled(True)
        self.ui.btnCamClose.setEnabled(False)
        self.ui.btnCapture.setEnabled(False)
        self.ui.lblCamStatus.setText("● Closed")
        self.ui.lblCamStatus.setStyleSheet(f"color:{ACCENT}; font-size:11px;")
        self.ui.lblFps.setText("-- FPS")
        self.statusBar().showMessage("📷 카메라 닫힘")

    def _on_frame(self, qimg: QImage):
        self._last_frame = qimg
        pix = QPixmap.fromImage(qimg)
        scaled = pix.scaled(
            self.ui.lblCamView.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.ui.lblCamView.setPixmap(scaled)

    def _on_fps(self, fps: float):
        self.ui.lblFps.setText(f"{fps:.1f} FPS")

    def _on_cam_error(self, msg: str):
        self.statusBar().showMessage(f"❌ 카메라 오류: {msg}")
        self._cam_close()

    def _cam_capture(self):
        if self._cam_thread is None:
            return

        import cv2, time

        frame = self._cam_thread.capture_frame()
        if frame is None:
            self.statusBar().showMessage("❌ 캡처 실패")
            return
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), f"capture_{ts}.png"
        )
        cv2.imwrite(path, frame)
        self.statusBar().showMessage(f"📷 저장됨: {path}")

    # ── App Close ──────────────────────────────────────────────────
    def closeEvent(self, event: QCloseEvent):
        self._cam_close()
        self._disconnect()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())
