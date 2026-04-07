"""
auto_handeye.py
핸드아이 캘리브레이션 자동 수집 시퀀스

UI 의 "자세 저장" 버튼 대신 이 시퀀스가:
1. 자세 이동
2. 안정화 대기
3. 체커보드 감지 확인
4. 샘플 자동 저장
을 반복함.

main_window.py 에 붙여넣고 버튼 하나로 실행.
"""

from PyQt5.QtCore import QThread, pyqtSignal
import time
import numpy as np


# ── 자동 수집 자세 목록 [j1, j2, j3, j4, j5] (degree) ────────────────
AUTO_POSES = [
    # J3 부하 줄임 (-50 → -35 로 완화, J4로 방향 보완)
    [0, 50, -35, 30, 0],
    [0, 55, -40, 30, 0],
    [0, 60, -45, 30, 0],
    # J1 좌우 변화
    [20, 50, -35, 30, 0],
    [-20, 50, -35, 30, 0],
    [35, 55, -40, 30, 0],
    [-35, 55, -40, 30, 0],
    [45, 50, -35, 35, 0],
    [-45, 50, -35, 35, 0],
    # J5 Wrist Roll 변화
    [0, 50, -35, 30, 40],
    [0, 50, -35, 30, -40],
    [20, 50, -35, 30, 30],
    [-20, 50, -35, 30, -30],
    # J4 변화
    [0, 55, -40, 20, 0],
    [0, 55, -40, 40, 0],
]


class AutoHandEyeThread(QThread):
    """
    Signals
    -------
    progress(current, total, message)   : 진행 상황
    sample_saved(count)                 : 샘플 저장됨
    pose_failed(pose_index, reason)     : 자세 실패 (건너뜀)
    finished_ok(total_saved)            : 완료
    finished_err(message)               : 오류 종료
    """

    progress = pyqtSignal(int, int, str)
    sample_saved = pyqtSignal(int)
    pose_failed = pyqtSignal(int, str)
    finished_ok = pyqtSignal(int)
    finished_err = pyqtSignal(str)

    def __init__(
        self,
        controller,
        calib_manager,
        kin,
        get_frame_func,
        move_wait_sec: float = 1.5,
        detect_timeout_sec: float = 3.0,
        parent=None,
    ):
        """
        Parameters
        ----------
        controller       : DynamixelController
        calib_manager    : CalibrationManager
        kin              : HoriKinematics
        get_frame_func   : callable → np.ndarray (최신 BGR 프레임 반환)
        move_wait_sec    : 이동 후 안정화 대기 시간 (초)
        detect_timeout_sec: 체커보드 감지 최대 대기 시간 (초)
        """
        super().__init__(parent)
        self._ctrl = controller
        self._calib = calib_manager
        self._kin = kin
        self._frame = get_frame_func
        self._wait = move_wait_sec
        self._timeout = detect_timeout_sec
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        total = len(AUTO_POSES)
        saved = 0

        for i, pose in enumerate(AUTO_POSES):
            if self._stop:
                self.finished_err.emit("사용자 중단")
                return

            self.progress.emit(i + 1, total, f"자세 {i+1}/{total} 이동 중...")

            # ── 1. 로봇 이동 ──────────────────────────────────────────
            target = {1: pose[0], 2: pose[1], 3: pose[2], 4: pose[3], 5: pose[4]}
            ok, msg = self._ctrl.write_positions(target)
            if not ok:
                self.pose_failed.emit(i, f"이동 실패: {msg}")
                continue

            # ── 2. 안정화 대기 ────────────────────────────────────────
            time.sleep(self._wait)

            # ── 3. 체커보드 감지 대기 ─────────────────────────────────
            self.progress.emit(i + 1, total, f"자세 {i+1}/{total} 체커보드 감지 중...")
            deadline = time.time() + self._timeout
            detected_frame = None

            while time.time() < deadline:
                if self._stop:
                    self.finished_err.emit("사용자 중단")
                    return

                frame = self._frame()
                if frame is None:
                    time.sleep(0.05)
                    continue

                _, found = self._calib.detect_corners(frame)
                if found:
                    detected_frame = frame.copy()
                    break
                time.sleep(0.05)

            if detected_frame is None:
                self.pose_failed.emit(i, "체커보드 감지 실패 (건너뜀)")
                continue

            # ── 4. 현재 관절각 읽기 ───────────────────────────────────
            angles_dict = self._ctrl.read_all_positions()
            if angles_dict is None:
                self.pose_failed.emit(i, "관절각 읽기 실패")
                continue

            try:
                angles = [
                    angles_dict[1],
                    angles_dict[2],
                    angles_dict[3],
                    angles_dict[4],
                    angles_dict[5],
                ]
            except KeyError:
                self.pose_failed.emit(i, "관절각 키 오류")
                continue

            # ── 5. FK → R, t ──────────────────────────────────────────
            R_g2b, t_g2b = self._kin.fk_for_handeye(*angles)

            # ── 6. 샘플 저장 ──────────────────────────────────────────
            if self._calib.add_he_sample(detected_frame, R_g2b, t_g2b):
                saved += 1
                self.sample_saved.emit(saved)
                self.progress.emit(
                    i + 1, total, f"✔ 자세 {i+1}/{total} 저장 완료 ({saved}장)"
                )
            else:
                self.pose_failed.emit(i, "샘플 추가 실패")

        self.finished_ok.emit(saved)
