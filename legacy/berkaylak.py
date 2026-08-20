import cv2
import numpy as np

def nothing(x):
    pass

# Initialize the video capture
cap = cv2.VideoCapture(0)

# Create a window for the trackbars
cv2.namedWindow("Trackbars")

# Create trackbars for HSV color range
cv2.createTrackbar("L - H", "Trackbars", 0, 179, nothing)
cv2.createTrackbar("L - S", "Trackbars", 0, 255, nothing)
cv2.createTrackbar("L - V", "Trackbars", 0, 255, nothing)
cv2.createTrackbar("U - H", "Trackbars", 179, 179, nothing)
cv2.createTrackbar("U - S", "Trackbars", 255, 255, nothing)
cv2.createTrackbar("U - V", "Trackbars", 255, 255, nothing)

def get_color_name(h, s, v):
    """
    Map HSV values to a color name.
    """
    if v < 50:
        return "Black"
    elif s < 50:
        return "Gray" if v < 200 else "White"
    elif h < 15 or h > 165:
        return "Red"
    elif 15 <= h < 35:
        return "Yellow"
    elif 35 <= h < 85:
        return "Green"
    elif 85 <= h < 125:
        return "Blue"
    elif 125 <= h < 165:
        return "Purple"
    else:
        return "Unknown"

while True:
    # Capture each frame from the camera
    ret, frame = cap.read()
    if not ret:
        break

    # Convert the frame to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Get values from the trackbars
    l_h = cv2.getTrackbarPos("L - H", "Trackbars")
    l_s = cv2.getTrackbarPos("L - S", "Trackbars")
    l_v = cv2.getTrackbarPos("L - V", "Trackbars")
    u_h = cv2.getTrackbarPos("U - H", "Trackbars")
    u_s = cv2.getTrackbarPos("U - S", "Trackbars")
    u_v = cv2.getTrackbarPos("U - V", "Trackbars")

    # Define lower and upper HSV bounds
    lower_bound = np.array([l_h, l_s, l_v])
    upper_bound = np.array([u_h, u_s, u_v])

    # Create a mask based on the HSV range
    mask = cv2.inRange(hsv, lower_bound, upper_bound)

    # Perform morphological operations to remove noise
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel)

    # Find contours based on the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        
        # Ignore small contours (noise)
        if area < 400:
            continue
        
        # Approximate the contour to a polygon
        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        x = approx.ravel()[0]
        y = approx.ravel()[1]

        # Calculate the contour's perimeter and circularity
        perimeter = cv2.arcLength(cnt, True)
        circularity = (4 * np.pi * area) / (perimeter * perimeter)

        # Check if the contour is circular based on the circularity value
        if circularity > 0.7:
            shape_name = "Circle"
        else:
            # Identify other shapes based on the number of vertices
            vertices = len(approx)
            if vertices == 3:
                shape_name = "Triangle"
            elif vertices == 4:
                # Check if it's a square or rectangle
                x, y, w, h = cv2.boundingRect(approx)
                aspect_ratio = float(w) / h
                if 0.95 <= aspect_ratio <= 1.05:
                    shape_name = "Square"
                else:
                    shape_name = "Rectangle"
            else:
                shape_name = "Unknown"

        # Draw the contours and boundary for the detected shape
        cv2.drawContours(frame, [approx], 0, (0, 255, 0), 5)  # Drawing the contour

        # Create a mask for the detected shape
        shape_mask = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(shape_mask, [approx], 0, 255, -1)

        # Compute the mean HSV value inside the shape
        mean_val = cv2.mean(hsv, mask=shape_mask)
        h, s, v = mean_val[0], mean_val[1], mean_val[2]

        # Adjust detection for light and white colors
        if s < 50 and v > 200:
            color_name = "White"  # Likely to be a light color
        else:
            color_name = get_color_name(h, s, v)

        # Display shape name and color
        cv2.putText(frame, f"{shape_name} - {color_name}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    # Show the frame and the mask
    cv2.imshow("Frame", frame)
    cv2.imshow("Mask", mask)

    # Break loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
