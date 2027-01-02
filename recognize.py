from collections import deque, Counter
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

#THIS ADDS BLACK BACKGROUNDS TO ALL TEXT DISPLAYED TO ENHANCE VISIBILITY
def draw_text(frame, text, position, scale, color, thickness=2):
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = position
    padding = 5

    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, scale, thickness
    )

    # Draw black background
    cv2.rectangle(
        frame,
        (x - padding, y - text_height - padding),
        (x + text_width + padding, y + baseline + padding),
        (0, 0, 0),
        -1
    )

    # Draw text
    cv2.putText(
        frame, text, (x, y), font,
        scale, color, thickness, cv2.LINE_AA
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
        num_hands=2,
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
    #WILL HELP WITH REJECTING UNKNOWN GESTURES
    confidence_threshold = 74

    prediction_histories = {
        "Left": deque(maxlen=7),
        "Right": deque(maxlen=7)
    }

    while True:
        success, frame = camera.read()

        if not success:
            break

        height, width, channels = frame.shape
        result = detect_hands(frame, detector)
        prediction = None

        detected_hands = set()
        hand_results = []

        if result.hand_landmarks:
            for i, hand in enumerate(result.hand_landmarks):
                handedness = result.handedness[i][0].category_name
                detected_hands.add(handedness)

                prediction_history = prediction_histories[handedness]

                draw_landmarks(frame, hand, width, height)

                # Extract and normalize coordinates
                features = extract_landmarks(hand)
                normalized_features = normalize_landmarks(features)
                # Convert left-hand coordinates to right-hand orientation
                if handedness == "Left":
                    for j in range(0, len(normalized_features), 3):
                        normalized_features[j] *= -1


                input_data = pd.DataFrame(
                    [normalized_features],
                    columns=model.feature_names_in_
                )
                probabilities = model.predict_proba(input_data)[0]
                best_index = probabilities.argmax()
                prediction = model.classes_[best_index]

                confidence = probabilities[best_index] * 100


                # Store prediction in history
                prediction_history.append(prediction)
                prediction_counts = Counter(prediction_history)

                stable_prediction, vote_count = (
                    prediction_counts.most_common(1)[0]
                )

                # Reject uncertain gestures
                if confidence < confidence_threshold:
                    prediction = "Unknown"

                elif vote_count >= 4:
                    prediction = stable_prediction

                    if prediction != "Unknown":
                        confidence = probabilities[
                            list(model.classes_).index(prediction)
                        ] * 100

                        if confidence < confidence_threshold:
                            prediction = "Unknown"

                else:
                    prediction = None


                label_x = width - 1 - int(
                    max(landmark.x for landmark in hand) * width
                )
                label_y = int(
                    min(landmark.y for landmark in hand) * height
                ) - 20

                label_x = max(10, min(label_x, width - 200))
                label_y = max(60, label_y)

                hand_results.append(
                    (handedness, prediction, confidence, label_x, label_y)
                )

        for side in prediction_histories:
            if side not in detected_hands:
                prediction_histories[side].clear()

        display_frame = cv2.flip(frame, 1)

        # Display individual hand results
        for side, letter, score, x, y in hand_results:

            draw_text(
                display_frame,
                side,
                (x, y - 35),
                0.7,
                (0, 255, 0)
            )

            if letter == "Unknown":
                draw_text(
                    display_frame,
                    "Unknown",
                    (x, y),
                    0.7,
                    (0, 0, 255)
                )

            elif letter is not None:
                draw_text(
                    display_frame,
                    f"{letter} - {score:.1f}%",
                    (x, y),
                    0.7,
                    (255, 255, 255)
                )

        # Calculate and display FPS
        current_time = time.perf_counter()
        fps = calculate_fps(current_time, previous_time)
        previous_time = current_time

        draw_text(
            display_frame,
            f"FPS: {int(fps)}",
            (20, 30),
            0.7,
            (0, 255, 255)
        )
        cv2.imshow("SignLanguageAI - Recognition", display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()