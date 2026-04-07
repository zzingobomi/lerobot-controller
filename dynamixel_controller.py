from dynamixel_sdk import *

# ── 컨트롤 테이블 주소 (XL430 / XL330 공통) ─────────────────────────────
ADDR_TORQUE_ENABLE = 64
ADDR_OPERATING_MODE = 11
ADDR_GOAL_POSITION = 116
ADDR_PRESENT_POSITION = 132
ADDR_PROFILE_VELOCITY = 112
ADDR_PROFILE_ACCELERATION = 108

LEN_GOAL_POSITION = 4
LEN_PRESENT_POSITION = 4

# ── 모터 설정 ─────────────────────────────────────────────────────────
PROTOCOL_VERSION = 2.0
BAUDRATE = 1000000

OPERATING_MODE_POSITION = 3  # 위치 제어 모드

ENCODER_RESOLUTION = 4096
CENTER_POSITION = 2048
DEGREES_PER_REVOLUTION = 360.0

ACCELETION_SPEED = 3  # 낮을수록 천천히 가속
VELOCITY_SPEED = 15  # 낮을수록 천천히 이동

# 관절별 모터 ID 및 각도 제한 정의
JOINT_CONFIG = {
    1: {"id": 1, "model": "XL430", "min_angle": -90.0, "max_angle": 90.0},
    2: {"id": 2, "model": "XL430", "min_angle": 0, "max_angle": 90.0},
    3: {"id": 3, "model": "XL430", "min_angle": -90.0, "max_angle": 0},
    4: {"id": 4, "model": "XL330", "min_angle": -90.0, "max_angle": 90.0},
    5: {"id": 5, "model": "XL330", "min_angle": -180.0, "max_angle": 180.0},
    6: {"id": 6, "model": "XL330", "min_angle": -180.0, "max_angle": 180.0},
}

ALL_IDS = [cfg["id"] for cfg in JOINT_CONFIG.values()]


def angle_to_position(angle: float) -> int:
    """각도(°) → 엔코더값"""
    pos = int(
        round((ENCODER_RESOLUTION * angle / DEGREES_PER_REVOLUTION) + CENTER_POSITION)
    )
    return max(0, min(4095, pos))


def position_to_angle(position: int) -> float:
    """엔코더값 → 각도(°)"""
    return round(
        (DEGREES_PER_REVOLUTION * (position - CENTER_POSITION)) / ENCODER_RESOLUTION, 1
    )


class DynamixelController:
    def __init__(self, port: str, baudrate: int = BAUDRATE):
        self.port = port
        self.baudrate = baudrate
        self.port_handler = None
        self.packet_handler = None
        self.connected = False

    # ── 연결 ──────────────────────────────────────────────────────────
    def connect(self) -> tuple[bool, str]:
        """포트 열기 + 통신 초기화"""
        try:
            self.port_handler = PortHandler(self.port)
            self.packet_handler = PacketHandler(PROTOCOL_VERSION)

            if not self.port_handler.openPort():
                return False, f"포트 열기 실패: {self.port}"
            if not self.port_handler.setBaudRate(self.baudrate):
                return False, f"보드레이트 설정 실패: {self.baudrate}"

            self.connected = True
            return True, "연결 성공"
        except Exception as e:
            return False, str(e)

    def disconnect(self):
        """토크 OFF 후 포트 닫기"""
        if self.connected:
            self.torque_all_off()
            self.port_handler.closePort()
            self.connected = False

    # ── 토크 제어 ──────────────────────────────────────────────────────
    def torque_on(self, dxl_id: int):
        self.packet_handler.write1ByteTxRx(
            self.port_handler, dxl_id, ADDR_TORQUE_ENABLE, 1
        )

    def torque_off(self, dxl_id: int):
        self.packet_handler.write1ByteTxRx(
            self.port_handler, dxl_id, ADDR_TORQUE_ENABLE, 0
        )

    def torque_all_on(self):
        for dxl_id in ALL_IDS:
            self.torque_on(dxl_id)

    def torque_all_off(self):
        for dxl_id in ALL_IDS:
            self.torque_off(dxl_id)

    # ── 초기화 ─────────────────────────────────────────────────────────
    def initialize_motors(self) -> tuple[bool, str]:
        """모든 모터 위치 제어 모드로 설정 + 토크 ON"""
        if not self.connected:
            return False, "연결되지 않음"
        try:
            for dxl_id in ALL_IDS:
                # 토크 OFF 후 모드 설정 (모드 변경은 토크 OFF 상태에서만 가능)
                self.torque_off(dxl_id)
                self.packet_handler.write1ByteTxRx(
                    self.port_handler,
                    dxl_id,
                    ADDR_OPERATING_MODE,
                    OPERATING_MODE_POSITION,
                )
                # ★ 속도/가속도 제한 추가
                self.packet_handler.write4ByteTxRx(
                    self.port_handler,
                    dxl_id,
                    ADDR_PROFILE_ACCELERATION,
                    ACCELETION_SPEED,
                )
                self.packet_handler.write4ByteTxRx(
                    self.port_handler,
                    dxl_id,
                    ADDR_PROFILE_VELOCITY,
                    VELOCITY_SPEED,
                )
                self.torque_on(dxl_id)
            return True, "모터 초기화 완료"
        except Exception as e:
            return False, str(e)

    # ── 위치 읽기 (SyncRead) ───────────────────────────────────────────
    def read_all_positions(self) -> dict[int, float] | None:
        """전체 모터 현재 각도 읽기. 실패 시 None 반환"""
        if not self.connected:
            return None
        try:
            group_sync_read = GroupSyncRead(
                self.port_handler,
                self.packet_handler,
                ADDR_PRESENT_POSITION,
                LEN_PRESENT_POSITION,
            )

            for dxl_id in ALL_IDS:
                group_sync_read.addParam(dxl_id)

            result = group_sync_read.txRxPacket()
            if result != COMM_SUCCESS:
                return None

            angles = {}
            for joint_num, cfg in JOINT_CONFIG.items():
                dxl_id = cfg["id"]
                if group_sync_read.isAvailable(
                    dxl_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION
                ):
                    raw = group_sync_read.getData(
                        dxl_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION
                    )
                    angles[joint_num] = position_to_angle(raw)
                else:
                    angles[joint_num] = None

            group_sync_read.clearParam()
            return angles
        except Exception:
            return None

    # ── 위치 쓰기 (SyncWrite) ──────────────────────────────────────────
    def write_positions(self, joint_angles: dict[int, float]) -> tuple[bool, str]:
        """
        joint_angles: {관절번호: 각도} 딕셔너리
        예) {1: 45.0, 3: -30.0}
        """
        if not self.connected:
            return False, "연결되지 않음"
        try:
            group_sync_write = GroupSyncWrite(
                self.port_handler,
                self.packet_handler,
                ADDR_GOAL_POSITION,
                LEN_GOAL_POSITION,
            )

            for joint_num, angle in joint_angles.items():
                cfg = JOINT_CONFIG[joint_num]
                angle = max(cfg["min_angle"], min(cfg["max_angle"], angle))
                pos = angle_to_position(angle)
                data = [
                    DXL_LOBYTE(DXL_LOWORD(pos)),
                    DXL_HIBYTE(DXL_LOWORD(pos)),
                    DXL_LOBYTE(DXL_HIWORD(pos)),
                    DXL_HIBYTE(DXL_HIWORD(pos)),
                ]
                group_sync_write.addParam(cfg["id"], data)

            result = group_sync_write.txPacket()
            group_sync_write.clearParam()

            if result != COMM_SUCCESS:
                return False, self.packet_handler.getTxRxResult(result)
            return True, "OK"
        except Exception as e:
            return False, str(e)

    def write_single_position(self, joint_num: int, angle: float) -> tuple[bool, str]:
        """단일 관절 이동"""
        return self.write_positions({joint_num: angle})
