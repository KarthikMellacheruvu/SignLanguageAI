import cv2
import mediapipe as mp
import time


connections = [
    (0, 1), (1, 2), (2, 3), (3, 4), #Thumb
    (5,6), (6,7), (7,8),            #Index
    (9,10), (10,11), (11,12),       #Middle
    (13,14), (14,15), (15,16),      #Ring
    (17,18), (18,19), (19,20),      #Pinky
    (0,17), (17,13), (13,9), (9,5), (5,1) #Palm
]


def calculate_fps(current_time, previous_time):
    if previous_time > 0 and current_time > previous_time:
        return 1 / (current_time - previous_time)
    else:
        return 0

def detect_hands(frame, detector):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format = mp.ImageFormat.SRGB,
        data = rgb_frame
    )
    return detector.detect(mp_image)

def draw_landmarks(frame, hand, width, height):
    points = []

    for landmark in hand:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))

        cv2.circle(
            img=frame,
            center=(x, y),
            radius=5,
            color=(0, 255, 0),
            thickness=-1
        )

    for start, end in connections:
        cv2.line(frame, points[start], points[end],
                 (255, 255, 255), 2)

    return points

def draw_labels(display_frame, labels):
    # Draw hand labels
    for label, label_x, label_y in labels:
        cv2.putText(
            display_frame,
            label,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

def main():
    max_hands = 2
    min_confidence = 0.5
    previous_time = 0
    fps_history = []
    frame_times = []

    base_options = mp.tasks.BaseOptions(model_asset_path = "hand_landmarker.task")
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options = base_options,
        num_hands = max_hands,
        min_hand_detection_confidence = min_confidence
    )
    detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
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

        height, width, channels = frame.shape
        result = detect_hands(frame, detector)
        labels = []

        if result.hand_landmarks:
            for i, hand in enumerate(result.hand_landmarks):
                label = result.handedness[i][0].category_name

                points = draw_landmarks(frame, hand, width, height)

                label_x = width - 1 - max(point[0] for point in points)
                label_y = min(point[1] for point in points) - 15

                label_x = max(0, min(label_x, width - 80))
                label_y = max(25, label_y)

                labels.append((label, label_x, label_y))

        # Display the live video
        # Mirror the webcam
        display_frame = cv2.flip(frame, 1)
        current_time = time.perf_counter()
        fps = calculate_fps(current_time, previous_time)
        if fps > 0:
            fps_history.append(fps)
            frame_times.append((current_time - previous_time)*1000)
        previous_time = current_time
        fps_text = f"FPS: {int(fps)}"
        cv2.putText(
            img = display_frame,
            text = fps_text,
            org = (10,30),
            fontFace = cv2.FONT_HERSHEY_SIMPLEX,
            fontScale = 0.8,
            color = (0, 255, 255),
            thickness = 2,
            lineType = cv2.LINE_AA
        )
        # Draw hand labels
        draw_labels(display_frame, labels)

        cv2.imshow("SignLanguageAI", display_frame)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    # Calculate performance statistics
    if frame_times:
        average_frame_time = sum(frame_times) / len(frame_times)
        average_fps = 1000 / average_frame_time
        minimum_fps = min(fps_history)
        maximum_fps = max(fps_history)
        print("\n--- Performance Summary ---")
        print(f"Average FPS: {average_fps:.2f}")
        print(f"Minimum FPS: {minimum_fps:.2f}")
        print(f"Maximum FPS: {maximum_fps:.2f}")
        print(f"Average Frame Time: {average_frame_time:.2f} ms")
        print(f"Total Measurements: {len(frame_times)}")


    # Release resources
    camera.release()
    detector.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
