import sys
import json
import os
from turtle import color
import cv2
import numpy as np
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

from calib_worker import CalibWorker
from gui import Ui_MainWindow
from dynamixel_controller import DynamixelController, JOINT_CONFIG
from monitor_thread import MonitorThread
from camera_thread import CameraThread
from calibration_manager import CalibrationManager
from hori_kinematics import HoriKinematics
from auto_handeye import AutoHandEyeThread
from pick_and_place import (
    PickAndPlaceThread,
    ColorDetector,
    CoordinateTransformer,
    COLOR_PROFILES,
    PLACE_POSITION,
)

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

CALIB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "intrinsic.json")
HE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_eye.json")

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
        self._init_calibration()
        self._init_kinematics()
        self._init_pick_place()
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

    # ── 캘리브레이션 초기화 ─────────────────────────────────────────────────
    def _init_calibration(self):
        self._calib = CalibrationManager()
        self._calib_frame: cv2.typing.MatLike | None = None
        self._calib_worker: CalibWorker | None = None

        if self._calib.load_intrinsic(CALIB_FILE):
            self._update_intrinsic_ui()
            self.ui.btnAddHESample.setEnabled(True)
            self.ui.btnAutoHandEye.setEnabled(True)
            self.statusBar().showMessage("✔ 내부 파라미터 로드됨: intrinsic.json")
        if self._calib.load_hand_eye(HE_FILE):
            self._update_he_ui()

        self.ui.lblCalibCamView.setStyleSheet(
            f"background:{BG}; border:1px solid {BORDER}; border-radius:4px; color:{DIM};"
        )

        self.ui.spinCbCols.valueChanged.connect(self._on_cb_changed)
        self.ui.spinCbRows.valueChanged.connect(self._on_cb_changed)
        self.ui.spinCbSize.valueChanged.connect(self._on_cb_changed)

        self.ui.btnAddSample.clicked.connect(self._calib_add_sample)
        self.ui.btnClearSamples.clicked.connect(self._calib_clear_samples)
        self.ui.btnCalcIntrinsic.clicked.connect(self._calib_calc_intrinsic)
        self.ui.btnAddHESample.clicked.connect(self._calib_add_he_sample)
        self.ui.btnClearHESamples.clicked.connect(self._calib_clear_he_samples)
        self.ui.btnCalcHandEye.clicked.connect(self._calib_calc_hand_eye)

        self.ui.btnAutoHandEye.clicked.connect(self._calib_auto_handeye)
        self.ui.btnStopHandEye.clicked.connect(self._calib_stop_handeye)
        self._auto_he_thread: AutoHandEyeThread | None = None

        self.ui.tabWidget.currentChanged.connect(self._on_tab_changed)

    def _on_cb_changed(self):
        self._calib.set_checkerboard(
            self.ui.spinCbCols.value(),
            self.ui.spinCbRows.value(),
            self.ui.spinCbSize.value(),
        )

    def _on_tab_changed(self, index: int):
        is_calib = self.ui.tabWidget.widget(index) == self.ui.tabCalibration
        if is_calib:
            self._start_calib_worker()
        else:
            self._stop_calib_worker()

    def _start_calib_worker(self):
        if self._calib_worker and self._calib_worker.isRunning():
            return
        self._calib_worker = CalibWorker(self._calib)
        self._calib_worker.result_ready.connect(self._on_calib_result)
        self._calib_worker.start_worker()

    def _stop_calib_worker(self):
        if self._calib_worker:
            self._calib_worker.stop_worker()
            self._calib_worker = None

    def _on_calib_frame(self, qimg: QImage):
        if self._calib_worker is None:
            return
        if self.ui.tabWidget.currentWidget() != self.ui.tabCalibration:
            return

        rgb = qimg.convertToFormat(QImage.Format.Format_RGB888)
        w, h = rgb.width(), rgb.height()
        ptr = rgb.bits()
        ptr.setsize(h * w * 3)
        bgr = cv2.cvtColor(
            np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 3)).copy(),
            cv2.COLOR_RGB2BGR,
        )
        self._calib_frame = bgr
        self._calib_worker.push_frame(bgr)

    def _on_calib_result(self, overlay: np.ndarray, found: bool):
        if found:
            self.ui.lblCalibDetect.setText("● 체커보드 감지됨")
            self.ui.lblCalibDetect.setStyleSheet(f"color:{GREEN}; font-size:11px;")
            self.ui.btnAddSample.setEnabled(True)
        else:
            self.ui.lblCalibDetect.setText("● 감지 안 됨")
            self.ui.lblCalibDetect.setStyleSheet(f"color:{ACCENT}; font-size:11px;")
            self.ui.btnAddSample.setEnabled(False)

        ov_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        oh, ow, ch = ov_rgb.shape
        pix = QPixmap.fromImage(
            QImage(ov_rgb.data, ow, oh, ch * ow, QImage.Format.Format_RGB888).copy()
        ).scaled(
            self.ui.lblCalibCamView.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.ui.lblCalibCamView.setPixmap(pix)

    # ── 내부 캘리브레이션 ──────────────────────────────────────────────────
    def _calib_add_sample(self):
        if self._calib_frame is None:
            return
        ok = self._calib.add_sample(self._calib_frame)
        if ok:
            count = self._calib.sample_count
            self.ui.lblSampleCount.setText(f"{count} / 20")
            self.statusBar().showMessage(f"✔ 샘플 추가됨 ({count}장)")
            if count >= 10:
                self.ui.btnCalcIntrinsic.setEnabled(True)
        else:
            self.statusBar().showMessage("⚠ 체커보드가 감지된 상태에서 추가하세요.")

    def _calib_clear_samples(self):
        self._calib.clear_samples()
        self.ui.lblSampleCount.setText("0 / 20")
        self.ui.btnCalcIntrinsic.setEnabled(False)
        self.ui.lblIntrinsicResult.setText("결과 없음")
        self.statusBar().showMessage("샘플 초기화됨")

    def _calib_calc_intrinsic(self):
        self.statusBar().showMessage("⏳ 캘리브레이션 계산 중...")
        QApplication.processEvents()

        ok, msg = self._calib.calibrate_intrinsic()
        if ok:
            self._calib.save_intrinsic(CALIB_FILE)
            self._update_intrinsic_ui()
            self.ui.btnAddHESample.setEnabled(True)
            self.statusBar().showMessage(
                f"✔ 내부 캘리브레이션 완료 — {CALIB_FILE} 저장됨"
            )
        else:
            self.ui.lblIntrinsicResult.setText(f"실패: {msg}")
            self.statusBar().showMessage(f"❌ {msg}")

    def _update_intrinsic_ui(self):
        if self._calib.K is None:
            return
        K = self._calib.K
        self.ui.lblIntrinsicResult.setText(
            f"RMS: {self._calib.rms:.4f} px\n"
            f"fx={K[0,0]:.1f}  fy={K[1,1]:.1f}\n"
            f"cx={K[0,2]:.1f}  cy={K[1,2]:.1f}"
        )
        self.ui.lblIntrinsicResult.setStyleSheet(f"color:{GREEN};")

    # ── 핸드아이 캘리브레이션 ──────────────────────────────────────────────
    def _calib_add_he_sample(self):
        if self._calib_frame is None:
            self.statusBar().showMessage("⚠ 카메라 신호 없음")
            return
        if self._calib.K is None:
            self.statusBar().showMessage("⚠ 내부 캘리브레이션 먼저 완료하세요.")
            return
        if not self.controller:
            self.statusBar().showMessage("⚠ 로봇 연결 필요")
            return
        if self._kin is None:
            self.statusBar().showMessage("⚠ Kinematics 로드 실패")
            return

        angles = self._get_current_angles()
        if angles is None:
            self.statusBar().showMessage("⚠ 관절각 읽기 실패")
            return

        # FK → R, t (gripper → base)
        R_g2b, t_g2b = self._kin.fk_for_handeye(*angles)

        if self._calib.add_he_sample(self._calib_frame, R_g2b, t_g2b):
            n = self._calib.he_sample_count
            self.ui.lblHESampleCount.setText(f"{n} / 15")
            self.statusBar().showMessage(
                f"✔ 핸드아이 샘플 추가 ({n}장)  "
                f"t=[{t_g2b[0,0]:.1f}, {t_g2b[1,0]:.1f}, {t_g2b[2,0]:.1f}]mm"
            )
            if n >= 5:
                self.ui.btnCalcHandEye.setEnabled(True)
        else:
            self.statusBar().showMessage("⚠ 체커보드가 감지된 상태에서 저장하세요.")

    def _calib_clear_he_samples(self):
        self._calib.clear_he_samples()
        self.ui.lblHESampleCount.setText("0 / 15")
        self.ui.btnCalcHandEye.setEnabled(False)
        self.ui.lblHandEyeResult.setText("결과 없음")
        self.statusBar().showMessage("핸드아이 샘플 초기화됨")

    def _calib_calc_hand_eye(self):
        ok, msg = self._calib.calibrate_hand_eye()
        if ok:
            self._calib.save_hand_eye(HE_FILE)
            self._update_he_ui()
            self.statusBar().showMessage(
                f"✔ 핸드아이 캘리브레이션 완료 — {HE_FILE} 저장됨"
            )
        else:
            self.ui.lblHandEyeResult.setText(f"실패: {msg}")
            self.statusBar().showMessage(f"❌ {msg}")

    def _update_he_ui(self):
        if self._calib.T_cam2ee is None:
            return
        t = self._calib.t_cam2ee.flatten()
        self.ui.lblHandEyeResult.setText(
            f"계산 완료\nt=[{t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f}] mm"
        )
        self.ui.lblHandEyeResult.setStyleSheet(f"color:{GREEN};")

    # ── Auto Hand-Eye Calibration ────────────────────────────────────────────

    def _calib_auto_handeye(self):
        """자동 핸드아이 캘리브레이션 시작"""
        if not self.controller:
            self.statusBar().showMessage("⚠ 로봇 연결 필요")
            return
        if self._calib.K is None:
            self.statusBar().showMessage("⚠ 내부 캘리브레이션 먼저 완료하세요.")
            return
        if self._kin is None:
            self.statusBar().showMessage("⚠ Kinematics 로드 실패")
            return
        if self._calib_frame is None:
            self.statusBar().showMessage("⚠ 카메라 신호 없음")
            return

        # 기존 샘플 초기화 여부 확인
        if self._calib.he_sample_count > 0:
            from PyQt5.QtWidgets import QMessageBox

            ret = QMessageBox.question(
                self,
                "확인",
                f"기존 샘플 {self._calib.he_sample_count}장이 있습니다.\n초기화하고 시작할까요?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ret == QMessageBox.Yes:
                self._calib.clear_he_samples()
                self.ui.lblHESampleCount.setText("0 / 15")

        self._auto_he_thread = AutoHandEyeThread(
            controller=self.controller,
            calib_manager=self._calib,
            kin=self._kin,
            get_frame_func=lambda: self._calib_frame,
            move_wait_sec=2.5,
            detect_timeout_sec=3.0,
        )
        self._auto_he_thread.progress.connect(self._on_he_progress)
        self._auto_he_thread.sample_saved.connect(self._on_he_sample_saved)
        self._auto_he_thread.pose_failed.connect(self._on_he_pose_failed)
        self._auto_he_thread.finished_ok.connect(self._on_he_finished_ok)
        self._auto_he_thread.finished_err.connect(self._on_he_finished_err)

        self.ui.btnAutoHandEye.setEnabled(False)
        self.ui.btnStopHandEye.setEnabled(True)
        self._auto_he_thread.start()

    def _calib_stop_handeye(self):
        if self._auto_he_thread:
            self._auto_he_thread.stop()
        self.ui.btnAutoHandEye.setEnabled(True)
        self.ui.btnStopHandEye.setEnabled(False)

    def _on_he_progress(self, current: int, total: int, msg: str):
        self.statusBar().showMessage(msg)
        self.ui.lblHESampleCount.setText(
            f"{self._calib.he_sample_count} / 15  [{current}/{total}]"
        )

    def _on_he_sample_saved(self, count: int):
        self.ui.lblHESampleCount.setText(f"{count} / 15")
        if count >= 5:
            self.ui.btnCalcHandEye.setEnabled(True)

    def _on_he_pose_failed(self, idx: int, reason: str):
        self.statusBar().showMessage(f"⚠ 자세 {idx+1} 건너뜀: {reason}")

    def _on_he_finished_ok(self, total_saved: int):
        self.ui.btnAutoHandEye.setEnabled(True)
        self.ui.btnStopHandEye.setEnabled(False)
        self._auto_he_thread = None
        self.statusBar().showMessage(
            f"✔ 자동 수집 완료 — {total_saved}장 저장됨. '핸드아이 계산' 버튼을 누르세요."
        )
        if total_saved >= 5:
            self.ui.btnCalcHandEye.setEnabled(True)

    def _on_he_finished_err(self, msg: str):
        self.ui.btnAutoHandEye.setEnabled(True)
        self.ui.btnStopHandEye.setEnabled(False)
        self._auto_he_thread = None
        self.statusBar().showMessage(f"❌ 자동 수집 중단: {msg}")

    # ── Kinematics ────────────────────────────────────────────
    def _init_kinematics(self):
        try:
            self._kin = HoriKinematics()
            self.statusBar().showMessage("✔ Kinematics 로드됨: hori_robot_arm.urdf")
        except FileNotFoundError as e:
            self._kin = None
            self.statusBar().showMessage(f"⚠ Kinematics 로드 실패: {e}")

    def _get_current_angles(self) -> list[float] | None:
        if not self.controller:
            return None
        angles = self.controller.read_all_positions()
        if angles is None:
            return None
        try:
            return [
                angles[1],
                angles[2],
                angles[3],
                angles[4],
                angles[5],
            ]
        except (KeyError, TypeError):
            return None

    def _fk_current(self) -> tuple[list[float], list[float]] | None:
        if self._kin is None:
            return None
        angles = self._get_current_angles()
        if angles is None:
            return None
        pos, _, _ = self._kin.fk(*angles)
        return pos.tolist(), angles

    def _move_to_xyz(self, x_mm: float, y_mm: float, z_mm: float) -> bool:
        """
        목표 XYZ(mm) 로 IK 계산 후 로봇 이동.
        픽앤플레이스에서 호출.
        """
        if self._kin is None or not self.controller:
            return False

        current = self._get_current_angles() or [0, 0, 0, 0, 0]
        ok, angles, err = self._kin.ik_from_current(x_mm, y_mm, z_mm, current)

        if not ok:
            self.statusBar().showMessage(
                f"❌ IK 실패 — 목표 위치 도달 불가 (오차 {err:.1f}mm)"
            )
            return False

        target = {
            1: angles[0],
            2: angles[1],
            3: angles[2],
            4: angles[3],
            5: angles[4],
        }
        ok2, msg = self.controller.write_positions(target)
        if ok2:
            self.statusBar().showMessage(
                f"→ IK 이동: [{x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f}]mm  오차 {err:.1f}mm"
            )
        else:
            self.statusBar().showMessage(f"❌ 모터 이동 실패: {msg}")
        return ok2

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
        self._cam_thread.frame_ready.connect(self._on_calib_frame)
        self._cam_thread.frame_ready.connect(self._on_pp_frame)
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
        self._stop_calib_worker()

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

    # ── Pick and Place ──────────────────────────────────────────────────
    def _init_pick_place(self):
        self._pp_frame: cv2.typing.MatLike | None = None
        self._pp_thread: PickAndPlaceThread | None = None
        self._detector = ColorDetector(color="red")
        self._transformer = None

        if os.path.exists(CALIB_FILE) and os.path.exists(HE_FILE):
            try:
                self._transformer = CoordinateTransformer(CALIB_FILE, HE_FILE)
                self.statusBar().showMessage("✔ 픽앤플레이스 준비됨")
            except Exception as e:
                self.statusBar().showMessage(f"⚠ 변환 행렬 로드 실패: {e}")

        self.ui.comboColor.addItems(list(COLOR_PROFILES.keys()))
        self.ui.comboColor.currentTextChanged.connect(self._on_color_changed)

        self.ui.btnPickPlace.clicked.connect(self._start_pick_place)
        self.ui.btnStopPickPlace.clicked.connect(self._stop_pick_place)

        self.ui.spinPlaceX.setValue(PLACE_POSITION[0])
        self.ui.spinPlaceY.setValue(PLACE_POSITION[1])
        self.ui.spinPlaceZ.setValue(PLACE_POSITION[2])

        self.ui.lblPPCamView.setStyleSheet(
            f"background:{BG}; border:1px solid {BORDER}; border-radius:4px; color:{DIM};"
        )

    def _on_color_changed(self, color: str):
        self._detector.set_color(color)

    def _on_pp_frame(self, qimg: QImage):
        if self.ui.tabWidget.currentWidget() != self.ui.tabPickPlace:
            return
        if self._detector is None:
            return

        rgb = qimg.convertToFormat(QImage.Format.Format_RGB888)
        w, h = rgb.width(), rgb.height()
        ptr = rgb.bits()
        ptr.setsize(h * w * 3)
        bgr = cv2.cvtColor(
            np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 3)).copy(),
            cv2.COLOR_RGB2BGR,
        )
        self._pp_frame = bgr

        objects = self._detector.detect(bgr)
        overlay = self._detector.draw(bgr, objects)

        ov_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        oh, ow, ch = ov_rgb.shape
        pix = QPixmap.fromImage(
            QImage(ov_rgb.data, ow, oh, ch * ow, QImage.Format.Format_RGB888).copy()
        ).scaled(
            self.ui.lblPPCamView.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.ui.lblPPCamView.setPixmap(pix)

        if objects:
            self.ui.lblPPDetect.setText(f"● {len(objects)}개 감지됨")
            self.ui.lblPPDetect.setStyleSheet(f"color:{GREEN}; font-size:11px;")
        else:
            self.ui.lblPPDetect.setText("● 감지 안 됨")
            self.ui.lblPPDetect.setStyleSheet(f"color:{ACCENT}; font-size:11px;")

    def _start_pick_place(self):
        if not self.controller:
            self.statusBar().showMessage("⚠ 로봇 연결 필요")
            return
        if self._kin is None:
            self.statusBar().showMessage("⚠ Kinematics 로드 실패")
            return
        if self._transformer is None:
            self.statusBar().showMessage("⚠ 캘리브레이션 파일 없음")
            return
        if self._pp_frame is None:
            self.statusBar().showMessage("⚠ 카메라 신호 없음")
            return

        place_pos = (
            self.ui.spinPlaceX.value(),
            self.ui.spinPlaceY.value(),
            self.ui.spinPlaceZ.value(),
        )

        self._pp_thread = PickAndPlaceThread(
            controller=self.controller,
            kin=self._kin,
            transformer=self._transformer,
            detector=self._detector,
            get_frame_func=lambda: self._pp_frame,
            place_pos=place_pos,
        )
        self._pp_thread.status.connect(self.statusBar().showMessage)
        # self._pp_thread.detected.connect(self._on_pp_detected)
        self._pp_thread.finished.connect(self._on_pp_finished)

        self.ui.btnPickPlace.setEnabled(False)
        self.ui.btnStopPickPlace.setEnabled(True)
        self._pp_thread.start()

    def _stop_pick_place(self):
        if self._pp_thread:
            self._pp_thread.stop()
            self._pp_thread.wait(3000)
        self.ui.btnPickPlace.setEnabled(True)
        self.ui.btnStopPickPlace.setEnabled(False)

    # def _on_pp_detected(self, overlay: np.ndarray):
    #     pass

    def _on_pp_finished(self, success: bool):
        self.ui.btnPickPlace.setEnabled(True)
        self.ui.btnStopPickPlace.setEnabled(False)
        self._pp_thread = None
        if success:
            print("픽앤플레이스 성공")
            # self.statusBar().showMessage("✅ 픽앤플레이스 완료!")
        else:
            print("픽앤플레이스 실패 또는 중단")
            # self.statusBar().showMessage("❌ 픽앤플레이스 실패 또는 중단")

    # ── App Close ──────────────────────────────────────────────────
    def closeEvent(self, event: QCloseEvent):
        if self._pp_thread:
            self._pp_thread.stop()
            self._pp_thread.wait(3000)
        self._cam_close()
        self._disconnect()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())
