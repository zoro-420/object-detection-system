import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open laptop webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access webcam.")
    exit()

print("Object Detection Started")
print("Press Q to quit")

while True:
    # Capture a frame
    ret, frame = cap.read()

    if not ret:
        print("Error: Cannot read webcam.")
        break

    # Detect objects
    results = model(frame, verbose=False)

    # Draw boxes and labels
    annotated_frame = results[0].plot()

    # Show the result
    cv2.imshow("Object Detection System", annotated_frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Close everything
cap.release()
cv2.destroyAllWindows()

print("Object Detection Stopped")