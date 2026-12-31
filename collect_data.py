import cv2
import mediapipe as mp
import csv
import os
from main import (detect_hands, draw_landmarks)

def extract_landmarks(hand):
    features = []

    for landmark in hand:
        features.append(landmark.x)
        features.append(landmark.y)
        features.append(landmark.z)

    return features

def normalize_landmarks(features):
    normalized = []

    # Get wrist coordinates
    wrist_x = features[0]
    wrist_y = features[1]
    wrist_z = features[2]

    # Make coordinates relative to the wrist
    for i in range(0, len(features), 3):
        normalized.append(features[i] - wrist_x)
        normalized.append(features[i + 1] - wrist_y)
        normalized.append(features[i + 2] - wrist_z)

    # Normalize hand size
    max_value = max(abs(value) for value in normalized)

    if max_value > 0:
        normalized = [value / max_value for value in normalized]

    return normalized

def main():
        max_hands = 1
        min_confidence = 0.7
        model_path = "hand_landmarker.task"
        base_options = mp.tasks.BaseOptions(model_asset_path = model_path)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options = base_options,
            num_hands = max_hands,
            min_hand_detection_confidence = min_confidence
        )
        detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            print("Unable to access camera.")
            detector.close()
            return
        while True:
            success, frame = camera.read()
            if not success:
                print("Unable to read camera.")
                break

            height, width, channels = frame.shape
            result = detect_hands(frame, detector)

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                draw_landmarks(frame, hand, width, height)

                features = extract_landmarks(hand)
                normalized = normalize_landmarks(features)

                print(normalized[:3])
                print(len(normalized))

            display_frame = cv2.flip(frame, 1)
            cv2.imshow("Data Collection", display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

        camera.release()
        cv2.destroyAllWindows()
        detector.close()


if __name__ == "__main__":
    main()

