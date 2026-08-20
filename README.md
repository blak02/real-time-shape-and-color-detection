# Real-Time Shape and Color Detection

A real-time **computer vision** application built with Python and OpenCV. The program captures webcam video, filters the image in HSV color space, detects contours, classifies basic geometric shapes, estimates their colors, and overlays the result on the live video.

> This project uses classical computer-vision techniques. It does not train or use a machine-learning model.

## Features

- Real-time webcam processing
- Adjustable HSV lower and upper bounds using OpenCV trackbars
- HSV-based color segmentation with `cv2.inRange()`
- Morphological erosion to reduce small mask noise
- Contour detection with `cv2.findContours()`
- Polygon approximation with `cv2.approxPolyDP()`
- Minimum contour-area filtering
- Shape classification:
  - Circle
  - Triangle
  - Square
  - Rectangle
  - Unknown
- Color classification:
  - Black
  - Gray
  - White
  - Red
  - Yellow
  - Green
  - Blue
  - Purple
- Live display of both the annotated webcam frame and binary mask

## How It Works

The processing pipeline is:

1. Capture a frame from the default webcam.
2. Convert the frame from BGR to HSV.
3. Read the HSV thresholds from six trackbars.
4. Create a binary mask for pixels inside the selected HSV range.
5. Apply erosion with a 5×5 kernel to reduce small noisy regions.
6. Find contours in the mask.
7. Ignore contours smaller than 400 pixels in area.
8. Approximate each contour as a polygon.
9. Use circularity and polygon vertex count to classify the shape.
10. Calculate the mean HSV value inside each detected shape and map it to a color name.
11. Draw the contour and the `Shape - Color` label on the live frame.

## Project Structure

```text
real-time-shape-color-detection/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── docs/
│   └── Shape_and_Color_Detection_Report.pdf
└── legacy/
    └── berkaylak.py
```

`legacy/berkaylak.py` is the original project source code. `main.py` is a cleaned, function-based version that preserves the same core detection logic while making the project easier to read and maintain.

## Requirements

- Python 3
- A webcam accessible as camera index `0`
- A desktop environment capable of displaying OpenCV GUI windows

Python packages:

- OpenCV (`opencv-python`)
- NumPy

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/real-time-shape-color-detection.git
cd real-time-shape-color-detection
```

Create and activate a virtual environment.

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the cleaned version:

```bash
python main.py
```

Or run the original implementation:

```bash
python legacy/berkaylak.py
```

Use the **Trackbars** window to adjust the lower and upper HSV values. The program displays:

- `Frame` — live video with detected contours and labels
- `Mask` — current HSV-filtered binary mask

Press **Q** to exit.

## Shape Classification Logic

- **Circle:** circularity greater than `0.7`
- **Triangle:** polygon approximation has 3 vertices
- **Square:** 4 vertices and bounding-box aspect ratio between `0.95` and `1.05`
- **Rectangle:** 4 vertices outside the square aspect-ratio range
- **Unknown:** other contour geometries

Circularity is calculated as:

```text
4π × area / perimeter²
```

## Color Classification Logic

The mean HSV value is calculated only inside the detected shape. The original project maps HSV ranges to a small set of human-readable color names: Black, Gray, White, Red, Yellow, Green, Blue, and Purple.

## Technical Report

The original project report is included at:

```text
docs/Shape_and_Color_Detection_Report.pdf
```

It explains the webcam capture, HSV trackbars, masking, erosion, contour detection, polygon approximation, and overall processing flow.

## Notes and Limitations

- Detection quality depends strongly on lighting and the HSV thresholds selected with the trackbars.
- The classifier is intended for simple geometric shapes with clear contours.
- Perspective distortion, overlapping objects, shadows, and noisy backgrounds can reduce accuracy.
- The default camera index is `0`. Systems with multiple cameras may require changing the index in the source code.

## Author

**Kemal Berkay Lak**  
Wrocław University of Science and Technology, Electronics and Computer Engineering
