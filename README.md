
# Guardex AI - Task 2: Classical Computer Vision Object Detection

## Overview

This project identifies and labels individual objects in an image
without using YOLO, pretrained object detectors or deep learning models.

The implementation uses classical computer vision techniques to
identify red apples and orange fruits from a single photograph.

## Objective

Find and label every instance of a new product on a production line
when no labelled dataset or trained object detector is available.

## Approach

1. Image acquisition: Load the input photograph.
2. HSV conversion: Convert BGR image into HSV colour space.
3. Colour segmentation: Apply HSV thresholds to identify red and orange regions.
4. Morphological operations: Remove noise and fill small gaps.
5. Watershed segmentation: Separate potentially touching objects.
6. Contour detection: Extract object boundaries and bounding boxes.
7. Classification: Use median Hue to classify red apples and oranges.
8. Output: Save a labelled image and CSV detection report.

## Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Google Colab

## Project Structure

Guardex_Task2_Classical_CV/
|
|-- task2_classical_cv.py
|-- Guardex_Task2.ipynb
|-- README.md
|-- requirements.txt
|-- .gitignore
|
|-- input/
|   |-- original_fruits.jpg
|
|-- output/
|   |-- guardex_task2_output.jpg
|
|-- reports/
    |-- guardex_task2_detection_report.csv

## Run Locally

Install dependencies:

    pip install -r requirements.txt

Run:

    python task2_classical_cv.py --image input/original_fruits.jpg

## Output

The system generates:

- Labelled image with bounding boxes.
- Object IDs and classifications.
- Bounding-box coordinates.
- Region area and median hue.
- CSV detection report.

## Limitations

- Colour-based detection depends on lighting and object colour.
- Similar background colours may cause false detections.
- Overlapping objects may be difficult to separate.
- Watershed performance depends on foreground marker quality.
- HSV thresholds may need adjustment for new products.

## Future Improvements

- Adaptive colour thresholding.
- Shape descriptors and texture-based classification.
- Improved segmentation for overlapping objects.
- Perspective and illumination correction.
- Optimization for edge devices.

## Note

This implementation uses classical image processing only.
It does not use YOLO or any pretrained object detection model.
