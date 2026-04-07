import json
import time
import cv2
import logging
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from dynamixel_controller import DynamixelController
from hori_kinematics import HoriKinematics

log_file = f"logs/pick_and_place_log.txt"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)


COLOR_PROFILES = {
    "red": [
        ((0, 100, 100), (10, 255, 255)),
        ((170, 100, 100), (180, 255, 255)),
    ],
    "blue": [
        ((100, 100, 100), (130, 255, 255)),
    ],
    "green": [
        ((40, 100, 100), (80, 255, 255)),
    ],
    "yellow": [
        ((20, 100, 100), (35, 255, 255)),
    ],
}

OBJECT_Z_MM = 0  # 물체의 실제 Z 높이
PICKUP_Z_OFFSET = 20.0  # 물체 중심보다 20mm 위에서 접근
LIFT_Z_MM = -50.0  # 들어올리기 높이
PLACE_POSITION = (150.0, -100.0, 0.0)


class ColorDetector:
    def __init__(self, color: str = "red", min_area: int = 500, max_area: int = 50000):
        self.set_color(color)
        self.min_area = min_area
        self.max_area = max_area

    def set_color(self, color: str):
        if color not in COLOR_PROFILES:
            raise ValueError(
                f"지원하지 않는 색상: {color}. " f"가능: {list(COLOR_PROFILES.keys())}"
            )
        self.color = color
        self.ranges = COLOR_PROFILES[color]

    def detect(self, frame: np.ndarray) -> list[dict]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in self.ranges:
            mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        objects = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (self.min_area <= area <= self.max_area):
                continue
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            x, y, w, h = cv2.boundingRect(cnt)
            objects.append(
                {
                    "cx": cx,
                    "cy": cy,
                    "area": area,
                    "bbox": (x, y, w, h),
                    "contour": cnt,
                }
            )

        objects.sort(key=lambda o: o["area"], reverse=True)
        return objects

    def draw(self, frame: np.ndarray, objects: list[dict]) -> np.ndarray:
        overlay = frame.copy()
        for i, obj in enumerate(objects):
            x, y, w, h = obj["bbox"]
            cx, cy = obj["cx"], obj["cy"]
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(overlay, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(
                overlay,
                f"#{i+1} ({cx},{cy})",
                (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
        return overlay


class CoordinateTransformer:
    def __init__(self, intrinsic_path: str, hand_eye_path: str):
        self.K = None
        self.dist = None
        self.T_cam2ee = None
        self._load(intrinsic_path, hand_eye_path)

    def _load(self, intrinsic_path: str, hand_eye_path: str):
        with open(intrinsic_path) as f:
            d = json.load(f)
        self.K = np.array(d["K"])
        self.dist = np.array(d["dist"])

        with open(hand_eye_path) as f:
            d = json.load(f)
        self.T_cam2ee = np.array(d["T_cam2ee"])

    def pixel_to_base(
        self, u: float, v: float, z_base_mm: float, T_ee2base: np.ndarray
    ) -> np.ndarray:
        """
        픽셀 좌표 (u, v) + 물체 Z(베이스 기준) → 베이스 좌표 XYZ

        Parameters
        ----------
        u, v         : 픽셀 좌표
        z_base_mm    : 물체의 Z 높이 (베이스 기준, mm)
        T_ee2base    : 현재 엔드이펙터 → 베이스 변환행렬 (FK 결과)

        Returns
        -------
        np.ndarray (3,) : 베이스 좌표 [x, y, z] mm
        """
        fx = self.K[0, 0]
        fy = self.K[1, 1]
        cx = self.K[0, 2]
        cy = self.K[1, 2]

        x_norm = (u - cx) / fx
        y_norm = (v - cy) / fy

        T_cam2base = T_ee2base @ self.T_cam2ee

        R = T_cam2base[:3, :3]
        t = T_cam2base[:3, 3]

        denom = R[2, 0] * x_norm + R[2, 1] * y_norm + R[2, 2]
        if abs(denom) < 1e-6:
            return None

        z_c = (z_base_mm - t[2]) / denom

        p_cam = np.array([x_norm * z_c, y_norm * z_c, z_c, 1.0])
        p_base = T_cam2base @ p_cam
        return p_base[:3]


class PickAndPlaceThread(QThread):
    status = pyqtSignal(str)
    detected = pyqtSignal(np.ndarray)
    finished = pyqtSignal(bool)

    def __init__(
        self,
        controller: DynamixelController,
        kin: HoriKinematics,
        transformer: CoordinateTransformer,
        detector: ColorDetector,
        get_frame_func,
        place_pos: tuple = PLACE_POSITION,
        parent=None,
    ):
        super().__init__(parent)
        self._ctrl = controller
        self._kin = kin
        self._transformer = transformer
        self._detector = detector
        self._frame = get_frame_func
        self._place_pos = place_pos
        self._stop = False
        logging.info("\n")
        logging.info("[INIT] PickAndPlaceThread initialized")

    def stop(self):
        self._stop = True

    def wait_until_reached(
        self,
        ctrl: DynamixelController,
        target_angles: dict[int, float],
        tol=0.5,
        timeout=3.0,
    ):
        import time

        start = time.time()

        while True:
            current = ctrl.read_all_positions()
            if current is None:
                continue

            error = max(abs(current[j] - target_angles[j]) for j in target_angles)

            if error < tol:
                return True

            if time.time() - start > timeout:
                return False

            time.sleep(0.05)

    def _gripper_open(self):
        self._ctrl.write_single_position(6, 50.0)
        time.sleep(0.5)

    # TODO: 현재는 고정된 각도로 닫음. 추후 토크 피드백 받아서 조절 가능하도록 개선
    def _gripper_close(self):
        self._ctrl.write_single_position(6, 90.0)
        time.sleep(0.8)

    def _move_xyz(self, x, y, z, wait=2.0) -> bool:
        logging.info(f"[MOVE] Target XYZ: ({x:.2f}, {y:.2f}, {z:.2f})")

        angles_dict = self._ctrl.read_all_positions()
        if angles_dict is None:
            logging.error("[MOVE] Failed to read current motor angles")
            return False
        current = [angles_dict.get(i, 0) for i in range(1, 6)]
        logging.info(f"[MOVE] Current angles: {current}")

        ok, angles, err = self._kin.ik_from_current(x, y, z, current)
        if not ok:
            logging.error(f"[MOVE] IK failed | err={err:.2f} mm")
            self.status.emit(f"❌ IK 실패 [{x:.0f},{y:.0f},{z:.0f}]mm 오차:{err:.1f}mm")
            return False

        logging.info(f"[MOVE] IK result angles: {angles}")

        fk_pos = self._kin.fk(*angles)[2][:3, 3] * 1000.0
        logging.info(f"[MOVE] FK predicted pos: {fk_pos}")

        target_vec = np.array([x, y, z])
        fk_err = np.linalg.norm(fk_pos - target_vec)
        logging.info(f"[MOVE] FK error: {fk_err:.2f} mm")

        target = {i + 1: angles[i] for i in range(5)}
        ok2, msg = self._ctrl.write_positions(target)
        if not ok2:
            logging.error(f"[MOVE] Motor write failed: {msg}")
            return False

        logging.info("[MOVE] Command sent to motors")
        self.status.emit(f"→ 이동: [{x:.0f},{y:.0f},{z:.0f}]mm")
        # time.sleep(wait)
        reached = self.wait_until_reached(self._ctrl, target, tol=0.5, timeout=3.0)
        if not reached:
            logging.warning("[MOVE] 목표 각도 도달 실패 (timeout)")
        else:
            logging.info("[MOVE] 목표 각도 도달 완료")

        actual_angles = self._ctrl.read_all_positions()
        if actual_angles:
            actual_list = [actual_angles.get(i, 0) for i in range(1, 6)]
            logging.info(f"[MOVE] Actual motor angles: {actual_list}")

            fk_actual = self._kin.fk(*actual_list)[2][:3, 3] * 1000.0
            logging.info(f"[MOVE] FK actual pos: {fk_actual}")

            real_err = np.linalg.norm(fk_actual - target_vec)
            logging.info(f"[MOVE] Real error: {real_err:.2f} mm")

        return True

    def run(self):
        logging.info("[RUN] Pick and place started")

        # 1. 물체 감지
        self.status.emit("🔍 물체 감지 중...")
        target_pos = None
        deadline = time.time() + 5.0

        while time.time() < deadline:
            if self._stop:
                logging.warning("[RUN] Stopped during detection")
                self.finished.emit(False)
                return

            frame = self._frame()
            if frame is None:
                time.sleep(0.05)
                continue

            objects = self._detector.detect(frame)
            # 여긴 필요없지 않을까..
            # overlay = self._detector.draw(frame, objects)
            # self.detected.emit(overlay)

            if objects:
                obj = objects[0]
                logging.info(
                    f"[VISION] Detected object at pixel: ({obj['cx']}, {obj['cy']}) area={obj['area']}"
                )
                self.status.emit(
                    f"✔ 물체 감지: 픽셀({obj['cx']}, {obj['cy']}) "
                    f"면적={obj['area']:.0f}px²"
                )

                # 2. 픽셀 → 베이스 좌표 변환
                angles_dict = self._ctrl.read_all_positions()
                if angles_dict is None:
                    logging.error("[VISION] Failed to read motor angles")
                    continue

                angles = [angles_dict.get(i, 0) for i in range(1, 6)]
                _, R_ee, T_fk = self._kin.fk(*angles)

                T_ee2base = T_fk.copy()
                T_ee2base[:3, 3] *= 1000.0

                pos = self._transformer.pixel_to_base(
                    obj["cx"], obj["cy"], OBJECT_Z_MM, T_ee2base
                )

                if pos is not None:
                    target_pos = pos
                    logging.info(f"[VISION] Transformed base position: {pos}")
                    self.status.emit(
                        f"📍 베이스 좌표: X={pos[0]:.1f} Y={pos[1]:.1f} Z={pos[2]:.1f}mm"
                    )
                    break
                else:
                    logging.warning("[VISION] pixel_to_base returned None")

            time.sleep(0.05)

        if target_pos is None:
            logging.error("[RUN] Failed to detect object")
            self.status.emit("❌ 물체 감지 실패")
            self.finished.emit(False)
            return

        if self._stop:
            self.finished.emit(False)
            return

        logging.info(f"[RUN] Final target position: {target_pos}")

        # 3. 그리퍼 열기
        logging.info("[RUN] Opening gripper")
        self.status.emit("✋ 그리퍼 열기")
        self._gripper_open()

        logging.info("[RUN] Approaching object")
        self.status.emit("⬆ 물체 위로 접근")
        approach_z = target_pos[2] + PICKUP_Z_OFFSET
        if not self._move_xyz(target_pos[0], target_pos[1], approach_z):
            self.finished.emit(False)
            return

        if self._stop:
            self.finished.emit(False)
            return

        # 5. 물체로 내려가기
        logging.info("[RUN] Moving to object position")
        self.status.emit("⬇ 물체로 이동")
        if not self._move_xyz(target_pos[0], target_pos[1], target_pos[2], wait=1.5):
            self.finished.emit(False)
            return

        # 6. 그리퍼 닫기
        logging.info("[RUN] Closing gripper to grasp object")
        self.status.emit("✊ 그리퍼 닫기 (집기)")
        self._gripper_close()

        # 7. 들어올리기
        logging.info("[RUN] Lifting object")
        self.status.emit("⬆ 들어올리기")
        if not self._move_xyz(target_pos[0], target_pos[1], LIFT_Z_MM):
            self.finished.emit(False)
            return

        if self._stop:
            # 긴급 정지: 현재 위치에 내려놓기
            logging.info("[RUN] Emergency stop - placing object at current position")
            self._gripper_open()
            self.finished.emit(False)
            return

        # 8. 놓을 위치로 이동
        logging.info("[RUN] Moving to place position")
        self.status.emit("➡ 목표 위치로 이동")
        px, py, pz = self._place_pos
        if not self._move_xyz(px, py, LIFT_Z_MM):  # 높이 유지하며 이동
            self.finished.emit(False)
            return
        if not self._move_xyz(px, py, pz, wait=1.5):  # 내려가기
            self.finished.emit(False)
            return

        # 9. 그리퍼 열기 (내려놓기)
        logging.info("[RUN] Releasing object")
        self.status.emit("✋ 내려놓기")
        self._gripper_open()
        time.sleep(0.5)

        # 10. 홈으로
        logging.info("[RUN] Returning to home position")
        self.status.emit("🏠 홈으로 복귀")
        self._move_xyz(150, 0, 0)

        logging.info("[RUN] Pick and place completed")
        self.status.emit("✅ 픽앤플레이스 완료!")
        self.finished.emit(True)
