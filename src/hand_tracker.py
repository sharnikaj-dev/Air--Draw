import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class HandTracker:
    def __init__(self, model_path="hand_landmarker.task", max_hands=1, detection_con=0.7):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_con
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.results = None

    def find_hands(self, img, draw=True):
        """Processes frame using MediaPipe Tasks API and optionally draws landmarks."""
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
        self.results = self.detector.detect(mp_image)

        if self.results.hand_landmarks and draw:
            for hand_landmarks in self.results.hand_landmarks:
                for landmark in hand_landmarks:
                    h, w, _ = img.shape
                    cx, cy = int(landmark.x * w), int(landmark.y * h)
                    cv2.circle(img, (cx, cy), 3, (0, 255, 0), cv2.FILLED)
        return img

    def get_position(self, img):
        """Extracts landmark coordinates for detected hand."""
        lm_list = []
        if self.results and self.results.hand_landmarks and len(self.results.hand_landmarks) > 0:
            my_hand = self.results.hand_landmarks[0]
            h, w, _ = img.shape
            for id, lm in enumerate(my_hand):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append([id, cx, cy])
        return lm_list

    def fingers_up(self, lm_list):
        """Checks if Index (ID 8) and Middle (ID 12) fingers are raised."""
        if len(lm_list) < 21:
            return [False, False]

        index_up = lm_list[8][2] < lm_list[6][2]
        middle_up = lm_list[12][2] < lm_list[10][2]

        return [index_up, middle_up]