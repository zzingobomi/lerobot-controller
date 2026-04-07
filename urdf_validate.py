"""
urdf_validate.py
URDF 검증 스크립트

사용법
------
1. 로봇을 원하는 자세로 놓기
2. 실제 집게 끝 위치를 자로 측정 (베이스 기준 X, Y, Z mm)
3. 아래 MEASURED 값에 입력
4. python urdf_validate.py 실행
5. FK 결과 vs 실측값 비교
"""

from hori_kinematics import HoriKinematics
import numpy as np

kin = HoriKinematics()

import ikpy.chain

chain = ikpy.chain.Chain.from_urdf_file("hori_robot_arm/urdf/hori_robot_arm.urdf")
for lnk in chain.links:
    print(lnk.name, getattr(lnk, "bounds", ""))

# ════════════════════════════════════════════════════════════
# 테스트 케이스 — 자세와 실측값 입력하세요
# X : Motor 1 축 중심에서 앞뒤 방향
# Y : Motor 1 축 중심에서 좌우 방향
# Z : Motor 1 축 중심에서 위아래 방향
# ════════════════════════════════════════════════════════════
tests = [
    {
        "name": "홈 포지션 (모두 0도)",
        "joints": (0, 0, 0, 0, 0),  # j1~j5 degree
        "measured": (210, 0, 90),  # 실측 X, Y, Z (mm) — 측정 후 입력
    },
    {
        "name": "J1=90도",
        "joints": (90, 0, 0, 0, 0),
        "measured": (0, 210, 90),
    },
]

# ════════════════════════════════════════════════════════════
sep = "=" * 55

for t in tests:
    print(f"\n{sep}")
    print(f"[{t['name']}]")
    print(
        f"  관절각: J1={t['joints'][0]}°  J2={t['joints'][1]}°  "
        f"J3={t['joints'][2]}°  J4={t['joints'][3]}°  J5={t['joints'][4]}°"
    )

    pos, R, _ = kin.fk(*t["joints"])
    print(f"\n  FK 결과  : X={pos[0]:+7.1f}mm  Y={pos[1]:+7.1f}mm  Z={pos[2]:+7.1f}mm")

    mx, my, mz = t["measured"]
    if None not in (mx, my, mz):
        ex = abs(pos[0] - mx)
        ey = abs(pos[1] - my)
        ez = abs(pos[2] - mz)
        total = np.sqrt(ex**2 + ey**2 + ez**2)
        print(f"  실측값   : X={mx:+7.1f}mm  Y={my:+7.1f}mm  Z={mz:+7.1f}mm")
        print(f"  오차     : X={ex:6.1f}mm  Y={ey:6.1f}mm  Z={ez:6.1f}mm")
        print(
            f"  총 오차  : {total:.1f}mm  {'✅ 양호' if total < 10 else '⚠ 재확인 필요'}"
        )
    else:
        print(f"  실측값   : (미입력 — measured 에 측정값 넣어주세요)")
