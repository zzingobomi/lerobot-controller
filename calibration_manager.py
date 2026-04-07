import json
import os
import numpy as np
import cv2


class CalibrationManager:

    def __init__(self, cb_cols: int = 8, cb_rows: int = 5, cb_size_mm: float = 25.0):
        self.set_checkerboard(cb_cols, cb_rows, cb_size_mm)

        # ── 내부 캘리브레이션 데이터 ──────────────────────────────
        self._obj_points: list[np.ndarray] = []
        self._img_points: list[np.ndarray] = []

        self.K: np.ndarray | None = None  # 카메라 행렬 3x3
        self.dist: np.ndarray | None = None  # 왜곡 계수 1x5
        self.rms: float | None = None  # 재투영 오차(픽셀)

        # ── 핸드아이 데이터 ───────────────────────────────────────
        self._he_R_gripper2base: list[np.ndarray] = []
        self._he_t_gripper2base: list[np.ndarray] = []
        self._he_R_target2cam: list[np.ndarray] = []
        self._he_t_target2cam: list[np.ndarray] = []

        self.R_cam2ee: np.ndarray | None = None  # 회전행렬 3x3
        self.t_cam2ee: np.ndarray | None = None  # 평행이동 3x1
        self.T_cam2ee: np.ndarray | None = None  # 변환행렬 4x4

    def set_checkerboard(self, cols: int, rows: int, size_mm: float):
        self.cb_cols = cols
        self.cb_rows = rows
        self.cb_size_mm = size_mm

        # 3D 기준 좌표 사전 계산 (z=0 평면)
        self._obj_p = np.zeros((cols * rows, 3), np.float32)
        self._obj_p[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * size_mm

    # ─────────────────────────────────────────────────────────────
    # 내부 캘리브레이션
    # ─────────────────────────────────────────────────────────────
    def detect_corners(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(
            gray,
            (self.cb_cols, self.cb_rows),
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_FAST_CHECK
            | cv2.CALIB_CB_NORMALIZE_IMAGE,
        )

        overlay = frame.copy()
        if found:
            # 서브픽셀 정밀도 향상
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            cv2.drawChessboardCorners(
                overlay, (self.cb_cols, self.cb_rows), corners, found
            )

        self._last_corners = corners if found else None
        self._last_found = found
        return overlay, found

    def add_sample(self, frame: np.ndarray) -> bool:
        if not self._last_found or self._last_corners is None:
            return False

        h, w = frame.shape[:2]
        self._img_size = (w, h)
        self._obj_points.append(self._obj_p.copy())
        self._img_points.append(self._last_corners.copy())
        return True

    def clear_samples(self):
        self._obj_points.clear()
        self._img_points.clear()
        self._img_size = None
        self.K = self.dist = self.rms = None

    @property
    def sample_count(self) -> int:
        return len(self._obj_points)

    def calibrate_intrinsic(self) -> tuple[bool, str]:
        if self.sample_count < 10:
            return False, f"샘플이 부족합니다 ({self.sample_count}/10 이상 필요)"
        if self._img_size is None:
            return False, "이미지 크기 정보 없음"

        try:
            rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
                self._obj_points,
                self._img_points,
                self._img_size,
                None,
                None,
            )
            self.rms = rms
            self.K = K
            self.dist = dist
            return True, (
                f"재투영 오차: {rms:.4f} px\n"
                f"fx={K[0,0]:.1f}  fy={K[1,1]:.1f}\n"
                f"cx={K[0,2]:.1f}  cy={K[1,2]:.1f}"
            )
        except cv2.error as e:
            return False, f"계산 실패: {e}"

    def save_intrinsic(self, path: str) -> bool:
        if self.K is None or self.dist is None:
            return False
        data = {
            "K": self.K.tolist(),
            "dist": self.dist.tolist(),
            "rms": float(self.rms),
            "image_size": list(self._img_size),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return True

    def load_intrinsic(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        try:
            with open(path) as f:
                data = json.load(f)
            self.K = np.array(data["K"])
            self.dist = np.array(data["dist"])
            self.rms = data.get("rms")
            self._img_size = tuple(data.get("image_size", [640, 480]))
            return True
        except Exception:
            return False

    # ─────────────────────────────────────────────────────────────
    # 핸드아이 캘리브레이션
    # ─────────────────────────────────────────────────────────────
    def add_he_sample(
        self,
        frame: np.ndarray,
        R_gripper2base: np.ndarray,
        t_gripper2base: np.ndarray,
    ) -> bool:
        if self.K is None:
            return False

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(
            gray, (self.cb_cols, self.cb_rows), None
        )
        if not found:
            return False

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        ok, rvec, tvec = cv2.solvePnP(self._obj_p, corners, self.K, self.dist)
        if not ok:
            return False

        R_target2cam, _ = cv2.Rodrigues(rvec)

        self._he_R_gripper2base.append(R_gripper2base.copy())
        self._he_t_gripper2base.append(t_gripper2base.reshape(3, 1).copy())
        self._he_R_target2cam.append(R_target2cam.copy())
        self._he_t_target2cam.append(tvec.copy())
        return True

    def clear_he_samples(self):
        self._he_R_gripper2base.clear()
        self._he_t_gripper2base.clear()
        self._he_R_target2cam.clear()
        self._he_t_target2cam.clear()
        self.R_cam2ee = self.t_cam2ee = self.T_cam2ee = None

    @property
    def he_sample_count(self) -> int:
        return len(self._he_R_gripper2base)

    def calibrate_hand_eye(self) -> tuple[bool, str]:
        if self.he_sample_count < 5:
            return False, f"샘플 부족 ({self.he_sample_count}/5 이상 필요)"

        try:
            R, t = cv2.calibrateHandEye(
                self._he_R_gripper2base,
                self._he_t_gripper2base,
                self._he_R_target2cam,
                self._he_t_target2cam,
                method=cv2.CALIB_HAND_EYE_TSAI,
            )
            self.R_cam2ee = R
            self.t_cam2ee = t

            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = t.flatten()
            self.T_cam2ee = T

            return True, (
                f"계산 완료\n" f"t = [{t[0,0]:.2f}, {t[1,0]:.2f}, {t[2,0]:.2f}] mm"
            )
        except cv2.error as e:
            return False, f"계산 실패: {e}"

    def save_hand_eye(self, path: str) -> bool:
        if self.T_cam2ee is None:
            return False
        data = {
            "R_cam2ee": self.R_cam2ee.tolist(),
            "t_cam2ee": self.t_cam2ee.tolist(),
            "T_cam2ee": self.T_cam2ee.tolist(),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return True

    def load_hand_eye(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        try:
            with open(path) as f:
                data = json.load(f)
            self.R_cam2ee = np.array(data["R_cam2ee"])
            self.t_cam2ee = np.array(data["t_cam2ee"])
            self.T_cam2ee = np.array(data["T_cam2ee"])
            return True
        except Exception:
            return False
