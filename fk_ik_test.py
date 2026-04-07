"""
fk_ik_test.py
hori_robot_arm.urdf 로 FK / IK 테스트

설치:
    pip install ikpy
"""

import numpy as np
import ikpy.chain
import matplotlib.pyplot as plt


# ── 유틸리티 함수 ──────────────────────────────────────────────────────
def deg2rad(d):
    return d * np.pi / 180.0


def rad2deg(r):
    return r * 180.0 / np.pi


# ── 체인 로드 ──────────────────────────────────────────────────────────
chain = ikpy.chain.Chain.from_urdf_file(
    "hori_robot_arm.urdf",
    active_links_mask=[False, True, True, True, True, True, False],
    #                   origin J1    J2    J3    J4    J5    EE
)

joints = [0, deg2rad(0), deg2rad(45), deg2rad(0), deg2rad(0), deg2rad(0), 0]


def show_robot(joints):
    chain.plot(joints, ax=None)
    plt.show()


print("로드된 링크:")
for i, lnk in enumerate(chain.links):
    print(f"  [{i}] {lnk.name}")


# ── FK ────────────────────────────────────────────────────────────────
def forward_kinematics(j1, j2, j3, j4, j5) -> np.ndarray:
    """
    Motor 각도(degree) → 엔드이펙터 XYZ (m)
    j1~j5 : Motor 1~5 각도 (degree)
    """
    joints = [
        0,  # origin 비활성
        deg2rad(j1),  # joint_1  Yaw
        deg2rad(j2),  # joint_2  Shoulder pitch
        deg2rad(j3),  # joint_3  Elbow pitch
        deg2rad(j4),  # joint_4  Wrist pitch
        deg2rad(j5),  # joint_5  Wrist roll
        0,  # EE     비활성
    ]
    T = chain.forward_kinematics(joints)
    return T[:3, 3]  # XYZ (m)


# ── IK ────────────────────────────────────────────────────────────────
def inverse_kinematics(
    x: float,
    y: float,
    z: float,
    initial_angles: list = None,
) -> tuple:
    """
    목표 위치 (m) → Motor 각도 (degree)

    Returns
    -------
    (success, [j1, j2, j3, j4, j5], error_mm)
    """
    if initial_angles is None:
        initial_angles = [0, 0, 0, 0, 0]

    full_init = [0] + [deg2rad(a) for a in initial_angles] + [0]

    result = chain.inverse_kinematics(
        target_position=[x, y, z],
        initial_position=full_init,
        optimizer="scalar",
    )

    # FK로 역검증
    T = chain.forward_kinematics(result)
    err_mm = np.linalg.norm(T[:3, 3] - np.array([x, y, z])) * 1000

    angles = [
        rad2deg(result[1]),
        rad2deg(result[2]),
        rad2deg(result[3]),
        rad2deg(result[4]),
        rad2deg(result[5]),
    ]

    return err_mm < 5.0, angles, err_mm


# ── 테스트 ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sep = "=" * 50

    print(f"\n{sep}")
    print("FK 테스트 1 — 홈 포지션 (모두 0도)")
    pos = forward_kinematics(0, 0, 0, 0, 0)
    print(f"  X={pos[0]*1000:.1f}mm  Y={pos[1]*1000:.1f}mm  Z={pos[2]*1000:.1f}mm")

    print(f"\n{sep}")
    print("FK 테스트 2 — J1=90, J2=45, J3=30, J4=0, J5=0")
    pos2 = forward_kinematics(90, 45, 30, 0, 0)
    print(f"  X={pos2[0]*1000:.1f}mm  Y={pos2[1]*1000:.1f}mm  Z={pos2[2]*1000:.1f}mm")

    print(f"\n{sep}")
    print("IK 테스트 — FK 결과 위치로 역산")
    ok, angles, err = inverse_kinematics(*pos2)
    print(f"  성공: {ok}  오차: {err:.2f}mm")
    print(
        f"  J1={angles[0]:.1f}°  J2={angles[1]:.1f}°  "
        f"J3={angles[2]:.1f}°  J4={angles[3]:.1f}°  J5={angles[4]:.1f}°"
    )
    print(f"  (기대값: J1=90, J2=45, J3=30, J4=0, J5=0)")

    print(f"\n{sep}")
    print("Wrist Roll 영향 테스트 — J5만 90도")
    pos3 = forward_kinematics(0, 0, 0, 0, 90)
    print(f"  X={pos3[0]*1000:.1f}mm  Y={pos3[1]*1000:.1f}mm  Z={pos3[2]*1000:.1f}mm")
    print(f"  (홈과 XYZ 같으면 Roll이 위치에 영향 없음 = 정상)")
