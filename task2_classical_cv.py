
import cv2
import numpy as np
import pandas as pd
import argparse
import os

def detect_fruits(image_path, output_dir="output"):

    os.makedirs(output_dir, exist_ok=True)

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Could not read input image.")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Red HSV ranges
    lower_red1 = np.array([0, 70, 40])
    upper_red1 = np.array([8, 255, 255])

    lower_red2 = np.array([170, 70, 40])
    upper_red2 = np.array([180, 255, 255])

    # Orange HSV range
    lower_orange = np.array([9, 70, 40])
    upper_orange = np.array([25, 255, 255])

    red_mask = cv2.bitwise_or(
        cv2.inRange(hsv, lower_red1, upper_red1),
        cv2.inRange(hsv, lower_red2, upper_red2)
    )

    orange_mask = cv2.inRange(
        hsv, lower_orange, upper_orange
    )

    combined_mask = cv2.bitwise_or(red_mask, orange_mask)

    kernel = np.ones((5, 5), np.uint8)

    opening = cv2.morphologyEx(
        combined_mask, cv2.MORPH_OPEN,
        kernel, iterations=2
    )

    clean_mask = cv2.morphologyEx(
        opening, cv2.MORPH_CLOSE,
        kernel, iterations=2
    )

    # Watershed segmentation
    dist_transform = cv2.distanceTransform(
        clean_mask, cv2.DIST_L2, 5
    )

    if dist_transform.max() == 0:
        raise ValueError("No foreground regions found. Adjust HSV thresholds.")

    _, sure_fg = cv2.threshold(
        dist_transform,
        0.35 * dist_transform.max(),
        255, 0
    )

    sure_fg = np.uint8(sure_fg)

    sure_bg = cv2.dilate(
        clean_mask, kernel, iterations=3
    )

    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)

    markers = markers + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(image.copy(), markers)

    result = image.copy()
    detections = []

    MIN_AREA = 500

    for label_id in np.unique(markers):

        if label_id <= 1:
            continue

        object_mask = np.uint8(markers == label_id) * 255

        object_mask = cv2.bitwise_and(
            object_mask, clean_mask
        )

        area = cv2.countNonZero(object_mask)

        if area < MIN_AREA:
            continue

        contours, _ = cv2.findContours(
            object_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            continue

        contour = max(contours, key=cv2.contourArea)

        x, y, w, h = cv2.boundingRect(contour)

        hue_values = hsv[:, :, 0][object_mask > 0]

        if len(hue_values) == 0:
            continue

        median_hue = float(np.median(hue_values))

        if median_hue <= 8 or median_hue >= 170:
            name = "Apple"
            color = (0, 255, 0)

        elif 9 <= median_hue <= 25:
            name = "Orange"
            color = (0, 165, 255)

        else:
            continue

        object_id = len(detections) + 1

        cv2.rectangle(
            result, (x, y), (x+w, y+h), color, 3
        )

        cv2.putText(
            result, name, (x, max(y-10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
        )

        detections.append({
            "Object_ID": object_id,
            "Object": name,
            "X": x,
            "Y": y,
            "Width": w,
            "Height": h,
            "Area": area,
            "Median_Hue": round(median_hue, 2)
        })

    report = pd.DataFrame(detections)

    output_path = os.path.join(
        output_dir, "guardex_task2_output.jpg"
    )

    report_path = os.path.join(
        output_dir, "guardex_task2_detection_report.csv"
    )

    cv2.imwrite(output_path, result)
    report.to_csv(report_path, index=False)

    print("Apples detected:", sum(report["Object"] == "Apple") if not report.empty else 0)
    print("Oranges detected:", sum(report["Object"] == "Orange") if not report.empty else 0)
    print("Total objects:", len(report))
    print("Output:", output_path)
    print("Report:", report_path)

    return result, report


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image", required=True,
        help="Path to input fruit image"
    )

    parser.add_argument(
        "--output", default="output",
        help="Output directory"
    )

    args = parser.parse_args()

    detect_fruits(args.image, args.output)
