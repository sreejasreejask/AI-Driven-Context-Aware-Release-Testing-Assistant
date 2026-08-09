import cv2
import time

# Load Haar Cascade models
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

# Start webcam
cap = cv2.VideoCapture(0)

eye_closed_start = None
status = "Normal"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    status = "Normal"

    for (x, y, w, h) in faces:
        # Draw face box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        face_gray = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(face_gray)

        # -----------------------------
        # FATIGUE DETECTION
        # -----------------------------
        if len(eyes) == 0:
            if eye_closed_start is None:
                eye_closed_start = time.time()
            else:
                if time.time() - eye_closed_start > 2:
                    status = "FATIGUE ALERT!"
        else:
            eye_closed_start = None

        # Draw eye boxes
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(frame[y:y+h, x:x+w],
                          (ex, ey), (ex+ew, ey+eh),
                          (0, 255, 0), 2)

        # -----------------------------
        # DISTRACTION DETECTION
        # -----------------------------
        frame_center_x = frame.shape[1] // 2
        face_center_x = x + w // 2

        if abs(face_center_x - frame_center_x) > 100:
            status = "DISTRACTED!"

    # Display status text
    cv2.putText(frame, status, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2)

    # Show video
    cv2.imshow("AI Driver Monitoring System", frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()