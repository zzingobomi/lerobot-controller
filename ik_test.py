import argparse
import logging
import time
import json
from datetime import datetime

import numpy as np

from dynamixel_controller import DynamixelController
from hori_kinematics import HoriKinematics


# ── 로깅 ─────────────────────────────
def setup_logger(ts=None):
    if ts is None:
        log_file = f"logs/ik_log.txt"
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"logs/ik_real_log_{ts}.txt"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    return log_file


# ── 메인 ─────────────────────────────
def main(x, y, z, ts=None):
    log_file = setup_logger(ts)
    logging.info(f"목표위치mm(x, y, z): ({x}, {y}, {z})")

    kin = HoriKinematics()
    ctrl = DynamixelController("COM6", 1000000)

    ok, msg = ctrl.connect()
    if not ok:
        logging.error(f"연결 실패: {msg}")
        return

    ok, msg = ctrl.initialize_motors()
    if not ok:
        logging.error(f"초기화 실패: {msg}")
        return

    angles = {1: 0.0, 2: 20.0, 3: -40.0, 4: 70.0, 5: 20.0, 6: 70.0}
    ok, msg = ctrl.write_positions(angles)
    if not ok:
        logging.error(f"각도 설정 실패: {msg}")
        return

    time.sleep(2.0)

    logging.info("모터 연결 완료")

    current = ctrl.read_all_positions()
    if current is None:
        logging.error("현재 각도 읽기 실패")
        return

    init_angles = [
        current[1],
        current[2],
        current[3],
        current[4],
        current[5],
    ]

    logging.info(f"Current angles: {init_angles}")

    # IK 계산
    ok, angles, err = kin.ik_from_current(x, y, z, init_angles)
    if not ok:
        logging.error(f"IK 실패 (err={err:.2f} mm)")
        return

    logging.info(f"IK result: {angles}")
    logging.info(f"IK error: {err:.2f} mm")

    # 안전 체크
    max_delta = max(abs(a - b) for a, b in zip(angles, init_angles))
    if max_delta > 90:
        logging.warning("각도 변화 너무 큼 → 실행 중단")
        return

    # 이동
    target = {
        1: angles[0],
        2: angles[1],
        3: angles[2],
        4: angles[3],
        5: angles[4],
    }

    logging.info("모터 이동 시작")
    ok, msg = ctrl.write_positions(target)
    if not ok:
        logging.error(f"이동 실패: {msg}")
        return

    time.sleep(2.0)

    # 실제 위치 읽기
    actual = ctrl.read_all_positions()
    if actual is None:
        logging.error("실제 각도 읽기 실패")
        return

    actual_angles = [
        actual[1],
        actual[2],
        actual[3],
        actual[4],
        actual[5],
    ]

    logging.info(f"Actual angles: {actual_angles}")

    # FK 검증
    pos, _, _ = kin.fk(*actual_angles)
    pos = np.array(pos)

    target_pos = np.array([x, y, z])
    err_real = np.linalg.norm(pos - target_pos)

    logging.info(f"FK result: {pos.tolist()}")
    logging.info(f"REAL error: {err_real:.2f} mm")
    logging.info(f"Delta: {(pos - target_pos).tolist()}")

    logging.info("테스트 완료")
    logging.info("\n")


# ── CLI ─────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--x", type=float, required=True)
    parser.add_argument("--y", type=float, required=True)
    parser.add_argument("--z", type=float, required=True)
    parser.add_argument("--ts", required=False)

    args = parser.parse_args()

    main(args.x, args.y, args.z, args.ts)
