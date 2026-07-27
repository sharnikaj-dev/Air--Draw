import cv2
import numpy as np
from hand_tracker import HandTracker

def main():
    cap = cv2.VideoCapture(0)
    tracker = HandTracker(max_hands=1, detection_con=0.8)

    canvas = None
    draw_color = (255, 0, 255)  # Magenta default
    brush_thickness = 8
    eraser_thickness = 50

    xp, yp = 0, 0  # Previous coordinates

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape

        if canvas is None:
            canvas = np.zeros((h, w, 3), np.uint8)

        # Detect hands
        frame = tracker.find_hands(frame)
        lm_list = tracker.get_position(frame)

        if len(lm_list) != 0:
            x1, y1 = lm_list[8][1], lm_list[8][2]   # Index tip
            x2, y2 = lm_list[12][1], lm_list[12][2] # Middle tip

            index_up, middle_up = tracker.fingers_up(lm_list)

            # --- Gesture 1: Selection Mode (Index + Middle finger UP) ---
            if index_up and middle_up:
                xp, yp = 0, 0
                cv2.rectangle(frame, (x1, y1 - 25), (x2, y2 + 25), draw_color, cv2.FILLED)

                # Top color bar interaction
                if y1 < 100:
                    if 50 < x1 < 150:
                        draw_color = (255, 0, 255)  # Magenta
                    elif 200 < x1 < 300:
                        draw_color = (255, 0, 0)    # Blue
                    elif 350 < x1 < 450:
                        draw_color = (0, 255, 0)    # Green
                    elif 500 < x1 < 600:
                        draw_color = (0, 0, 0)      # Eraser

            # --- Gesture 2: Draw Mode (Only Index finger UP) ---
            elif index_up and not middle_up:
                cv2.circle(frame, (x1, y1), 8, draw_color, cv2.FILLED)

                if xp == 0 and yp == 0:
                    xp, yp = x1, y1

                thickness = eraser_thickness if draw_color == (0, 0, 0) else brush_thickness

                cv2.line(frame, (xp, yp), (x1, y1), draw_color, thickness)
                cv2.line(canvas, (xp, yp), (x1, y1), draw_color, thickness)

                xp, yp = x1, y1

        # Draw UI Color Palette
        cv2.rectangle(frame, (50, 10), (150, 90), (255, 0, 255), cv2.FILLED)
        cv2.rectangle(frame, (200, 10), (300, 90), (255, 0, 0), cv2.FILLED)
        cv2.rectangle(frame, (350, 10), (450, 90), (0, 255, 0), cv2.FILLED)
        cv2.rectangle(frame, (500, 10), (600, 90), (0, 0, 0), cv2.FILLED)
        cv2.putText(frame, "ERASE", (515, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Overlay canvas onto video stream
        img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, img_inv = cv2.threshold(img_gray, 20, 255, cv2.THRESH_BINARY_INV)
        img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
        frame = cv2.bitwise_and(frame, img_inv)
        frame = cv2.bitwise_or(frame, canvas)

        cv2.imshow("Air Draw", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            canvas = np.zeros((h, w, 3), np.uint8)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()