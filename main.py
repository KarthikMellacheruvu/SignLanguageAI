import cv2

# Access the default webcam
camera = cv2.VideoCapture(0)

# Check if the camera is available
if not camera.isOpened():
    print("Unable to access webcam")
    exit()

while True:
    # Capture a single frame
    success, frame = camera.read()

    if not success:
        print("Unable to read frame")
        break

    # Mirror the image
    frame = cv2.flip(frame, 1)

    # Display the live video
    cv2.imshow("SignLanguageAI", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
camera.release()
cv2.destroyAllWindows()

