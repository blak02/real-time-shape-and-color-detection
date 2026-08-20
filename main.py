"""Real-time shape and color detection using OpenCV and HSV filtering.

This is a cleaned, function-based version of the original student project.
The original implementation is preserved unchanged in legacy/berkaylak.py.
"""

import cv2
import numpy as np


TRACKBAR_WINDOW = "Trackbars"
FRAME_WINDOW = "Frame"
MASK_WINDOW = "Mask"
MIN_CONTOUR_AREA = 400
CIRCULARITY_THRESHOLD = 0.7


def nothing(_):
    """OpenCV trackbar callback placeholder."""
    pass


def get_color_name(h, s, v):
    """Map an HSV value to a basic color name."""
    if v < 50:
        return "Black"
    if s < 50:
        return "Gray" if v < 200 else "White"
    if h < 15 or h > 165:
        return "Red"
    if 15 <= h < 35:
        return "Yellow"
    if 35 <= h < 85:
        return "Green"
    if 85 <= h < 125:
        return "Blue"
    if 125 <= h < 165:
        return "Purple"
    return "Unknown"


def create_trackbars():
    """Create HSV lower/upper-bound controls."""
    cv2.namedWindow(TRACKBAR_WINDOW)
    cv2.createTrackbar("L - H", TRACKBAR_WINDOW, 0, 179, nothing)
    cv2.createTrackbar("L - S", TRACKBAR_WINDOW, 0, 255, nothing)
    cv2.createTrackbar("L - V", TRACKBAR_WINDOW, 0, 255, nothing)
    cv2.createTrackbar("U - H", TRACKBAR_WINDOW, 179, 179, nothing)
    cv2.createTrackbar("U - S", TRACKBAR_WINDOW, 255, 255, nothing)
    cv2.createTrackbar("U - V", TRACKBAR_WINDOW, 255, 255, nothing)


def read_hsv_bounds():
    """Read current HSV bounds from the trackbars."""
    lower = np.array(
        [
            cv2.getTrackbarPos("L - H", TRACKBAR_WINDOW),
            cv2.getTrackbarPos("L - S", TRACKBAR_WINDOW),
            cv2.getTrackbarPos("L - V", TRACKBAR_WINDOW),
        ]
    )
    upper = np.array(
        [
            cv2.getTrackbarPos("U - H", TRACKBAR_WINDOW),
            cv2.getTrackbarPos("U - S", TRACKBAR_WINDOW),
            cv2.getTrackbarPos("U - V", TRACKBAR_WINDOW),
        ]
    )
    return lower, upper


def classify_shape(contour, approx, area):
    """Classify a contour as circle, triangle, square, rectangle, or unknown."""
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return "Unknown"

    circularity = (4 * np.pi * area) / (perimeter * perimeter)
    if circularity > CIRCULARITY_THRESHOLD:
        return "Circle"

    vertices = len(approx)
    if vertices == 3:
        return "Triangle"

    if vertices == 4:
        _, _, width, height = cv2.boundingRect(approx)
        if height == 0:
            return "Unknown"
        aspect_ratio = float(width) / height
        return "Square" if 0.95 <= aspect_ratio <= 1.05 else "Rectangle"

    return "Unknown"


def process_frame(frame, lower_bound, upper_bound):
    """Apply HSV filtering, detect contours, and annotate shape/color labels."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_bound, upper_bound)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_CONTOUR_AREA:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 0:
            continue

        label_x = int(approx.ravel()[0])
        label_y = int(approx.ravel()[1])
        shape_name = classify_shape(contour, approx, area)

        cv2.drawContours(frame, [approx], 0, (0, 255, 0), 5)

        shape_mask = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(shape_mask, [approx], 0, 255, -1)
        mean_h, mean_s, mean_v, _ = cv2.mean(hsv, mask=shape_mask)

        if mean_s < 50 and mean_v > 200:
            color_name = "White"
        else:
            color_name = get_color_name(mean_h, mean_s, mean_v)

        cv2.putText(
            frame,
            f"{shape_name} - {color_name}",
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2,
        )

    return frame, mask


def main():
    """Run real-time detection using the default webcam."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open the default webcam (camera index 0).")

    create_trackbars()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            lower_bound, upper_bound = read_hsv_bounds()
            annotated_frame, mask = process_frame(frame, lower_bound, upper_bound)

            cv2.imshow(FRAME_WINDOW, annotated_frame)
            cv2.imshow(MASK_WINDOW, mask)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
