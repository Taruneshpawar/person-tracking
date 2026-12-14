import cv2

camera_index = 1   # try 1 first

cap = cv2.VideoCapture(camera_index)

if not cap.isOpened():
    print("Could not open camera")
    exit()

print(f"Opened camera {camera_index}")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break

    cv2.imshow(f"Camera {camera_index}", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()