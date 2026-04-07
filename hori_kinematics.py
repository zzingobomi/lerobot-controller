import os
import numpy as np
import ikpy.chain

_URDF_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "hori_robot_arm/urdf/hori_robot_arm.urdf",
)

# 활성 링크 마스크
# [origin, J1(Yaw), J2(Shoulder), J3(Elbow), J4(WristPitch), J5(WristRoll), EE(fixed)]
_ACTIVE_MASK = [False, True, True, True, True, True, False]


class HoriKinematics:
    """
    HORI 로봇팔 FK / IK

    Motor 매핑
    ----------
    j1 (Motor 1, XL430) : Yaw        베이스 좌우
    j2 (Motor 2, XL430) : Pitch      숄더
    j3 (Motor 3, XL430) : Pitch      엘보우
    j4 (Motor 4, XL330) : Pitch      리스트
    j5 (Motor 5, XL330) : Roll       손목 회전
    (Motor 6 집게 — FK 제외)
    """

    def __init__(self, urdf_path: str = _URDF_PATH):
        if not os.path.exists(urdf_path):
            raise FileNotFoundError(f"URDF 파일을 찾을 수 없음: {urdf_path}")
        self._chain = ikpy.chain.Chain.from_urdf_file(
            urdf_path,
            active_links_mask=_ACTIVE_MASK,
        )

    # ── 내부 헬퍼 ────────────────────────────────────────────────────
    @staticmethod
    def _d2r(deg: float) -> float:
        return deg * np.pi / 180.0

    @staticmethod
    def _r2d(rad: float) -> float:
        return rad * 180.0 / np.pi

    def _joints_vec(self, j1, j2, j3, j4, j5) -> list[float]:
        """관절각(degree) → ikpy 입력 벡터"""
        return [
            0,  # origin  비활성
            self._d2r(j1),  # joint_1
            self._d2r(j2),  # joint_2
            self._d2r(j3),  # joint_3
            self._d2r(j4),  # joint_4
            self._d2r(j5),  # joint_5
            0,  # EE      비활성
        ]

    # ── FK ───────────────────────────────────────────────────────────
    def fk(
        self, j1: float, j2: float, j3: float, j4: float, j5: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        순기구학 (Forward Kinematics)

        Parameters
        ----------
        j1~j5 : Motor 1~5 각도 (degree)

        Returns
        -------
        pos : np.ndarray (3,)   엔드이펙터 XYZ (mm)
        R   : np.ndarray (3,3)  엔드이펙터 회전행렬
        T   : np.ndarray (4,4)  엔드이펙터 변환행렬
        """
        T = self._chain.forward_kinematics(self._joints_vec(j1, j2, j3, j4, j5))
        pos = T[:3, 3] * 1000.0  # m → mm
        R = T[:3, :3]
        return pos, R, T

    def fk_position(
        self, j1: float, j2: float, j3: float, j4: float, j5: float
    ) -> np.ndarray:
        """FK 결과에서 XYZ(mm)만 반환"""
        pos, _, _ = self.fk(j1, j2, j3, j4, j5)
        return pos

    def fk_for_handeye(
        self, j1: float, j2: float, j3: float, j4: float, j5: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        핸드아이 캘리브레이션용 gripper→base 변환 반환

        Returns
        -------
        R_gripper2base : np.ndarray (3,3)
        t_gripper2base : np.ndarray (3,1)  단위: mm
        """
        pos, R, _ = self.fk(j1, j2, j3, j4, j5)
        t = pos.reshape(3, 1)
        return R, t

    # ── IK ───────────────────────────────────────────────────────────
    def ik(
        self,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        initial_angles: list[float] | None = None,
        tol_mm: float = 5.0,
    ) -> tuple[bool, list[float], float]:
        """
        역기구학 (Inverse Kinematics)

        Parameters
        ----------
        x_mm, y_mm, z_mm : 목표 위치 (mm)
        initial_angles    : 초기 추정값 [j1~j5] (degree), None 이면 0도
        tol_mm            : 성공 판단 오차 기준 (mm), 기본 5mm

        Returns
        -------
        success    : bool
        angles_deg : list[float]  [j1, j2, j3, j4, j5] (degree)
        error_mm   : float        실제 오차 (mm)
        """
        if initial_angles is None:
            initial_angles = [0.0, 0.0, 0.0, 0.0, 0.0]

        init_vec = self._joints_vec(*initial_angles)
        target_m = [x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0]

        result = self._chain.inverse_kinematics(
            target_position=target_m,
            initial_position=init_vec,
            optimizer="scalar",
        )

        # FK로 역검증
        T_check = self._chain.forward_kinematics(result)
        actual = T_check[:3, 3] * 1000.0
        error = float(np.linalg.norm(actual - np.array(target_m) * 1000.0))

        angles = [
            self._r2d(result[1]),
            self._r2d(result[2]),
            self._r2d(result[3]),
            self._r2d(result[4]),
            self._r2d(result[5]),
        ]
        return error <= tol_mm, angles, error

    def ik_from_current(
        self,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        current_angles: list[float],
        tol_mm: float = 5.0,
    ) -> tuple[bool, list[float], float]:
        """
        현재 관절각을 초기값으로 사용하는 IK
        (연속 이동 시 더 안정적인 해를 찾음)
        """
        return self.ik(x_mm, y_mm, z_mm, initial_angles=current_angles, tol_mm=tol_mm)

    # ── 유틸 ─────────────────────────────────────────────────────────
    def workspace_check(self, x_mm: float, y_mm: float, z_mm: float) -> bool:
        """목표 위치가 작업 공간 내에 있는지 간단 검사"""
        dist = float(np.sqrt(x_mm**2 + y_mm**2 + z_mm**2))
        ok, _, err = self.ik(x_mm, y_mm, z_mm)
        return ok and err < 10.0
