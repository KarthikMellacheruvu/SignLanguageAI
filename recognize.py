import cv2
import mediapipe as mp
import joblib
import pandas as pd
import time

from main import (
    detect_hands,
    draw_landmarks,
    calculate_fps
)

from collect_data import (
    extract_landmarks,
    normalize_landmarks
)

def main():
    model = joblib.load("models/random_forest.joblib")

    print("Model loaded successfully.")
    print("Supported letters:", model.classes_)
    print("Input features:", model.n_features_in_)

    # Initialize hand detector
    base_options = mp.tasks.BaseOptions(
        model_asset_path="hand_landmarker.task"
    )

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.7
    )

    detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    # Access webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Unable to access webcam.")
        detector.close()
        return

    previous_time = 0

    while True:
        success, frame = camera.read()

        if not success:
            break

        height, width, channels = frame.shape
        result = detect_hands(frame, detector)
        prediction = None

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]

            draw_landmarks(frame, hand, width, height)

            # Extract and normalize coordinates
            features = extract_landmarks(hand)
            normalized_features = normalize_landmarks(features)

            input_data = pd.DataFrame(
                [normalized_features],
                columns=model.feature_names_in_
            )

            # Calculate prediction probabilities
            probabilities = model.predict_proba(input_data)[0]

            # Find the highest-scoring letter
            best_index = probabilities.argmax()
            prediction = model.classes_[best_index]

            # Calculate confidence percentage
            confidence = probabilities[best_index] * 100


        display_frame = cv2.flip(frame, 1)
        # Display predicted letter
        if prediction is not None:
            cv2.putText(
                display_frame,
                f"Letter: {prediction}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3,
                cv2.LINE_AA
            )
            # Display prediction confidence
            cv2.putText(
                display_frame,
                f"Confidence: {confidence:.1f}%",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
            # Calculate and display FPS
            current_time = time.perf_counter()
            fps = calculate_fps(current_time, previous_time)
            previous_time = current_time

            cv2.putText(
                display_frame,
                f"FPS: {int(fps)}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )
        cv2.imshow("SignLanguageAI - Recognition", display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()