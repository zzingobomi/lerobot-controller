import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("카메라 열기 실패")
    exit()

print("카메라 열림!")

while True:
    ret, frame = cap.read()

    if not ret:
        print("프레임 못 가져옴")
        break

    # 해상도 출력
    h, w = frame.shape[:2]
    cv2.putText(
        frame, f"{w}x{h}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
    )

    cv2.imshow("camera", frame)

    if cv2.waitKey(1) == 27:  # ESC 누르면 종료
        break

cap.release()
cv2.destroyAllWindows()
