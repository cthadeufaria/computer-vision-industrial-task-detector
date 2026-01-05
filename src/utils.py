import cv2 as cv
import numpy as np
from typing import Tuple, List, Optional


def extract_yellow_mask(
    frame: np.ndarray,
    use_backproj: bool = False,
    sample_rois: Optional[List[np.ndarray]] = None,
    hsv_lower: Optional[Tuple[int, int, int]] = None,
    hsv_upper: Optional[Tuple[int, int, int]] = None,
    morph_kernel_size: int = 5,
    min_area: int = 200,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:

    if frame is None:
        raise ValueError("frame must be a valid image")

    # convert to HSV for color segmentation and LAB for lightness-based filtering
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    lab = cv.cvtColor(frame, cv.COLOR_BGR2LAB)
    L_channel = lab[:, :, 0]
    V_channel = hsv[:, :, 2]

    if use_backproj and sample_rois:
        # Build histogram from provided sample ROIs (expect BGR images)
        hsv_samples = [cv.cvtColor(r, cv.COLOR_BGR2HSV) for r in sample_rois]
        # concatenate into one big array along rows
        all_samples = np.vstack([s.reshape(-1, 3) for s in hsv_samples])
        # calc 2D histogram for H and S channels
        hist = cv.calcHist([all_samples.astype(np.uint8)], [0, 1], None, [180, 256], [0, 180, 0, 256])
        cv.normalize(hist, hist, 0, 255, cv.NORM_MINMAX)

    # backproject
        backproj = cv.calcBackProject([hsv], [0, 1], hist, [0, 180, 0, 256], scale=1)
        # smooth and threshold
        disc = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
        cv.filter2D(backproj, -1, disc, backproj)
        _, mask = cv.threshold(backproj, 50, 255, cv.THRESH_BINARY)
        mask = mask.astype('uint8')
    else:
        # default HSV range for yellow (tweak if necessary)
        if hsv_lower is None:
            # H: 15-40 is a common yellow range; S and V thresholds reduce noise
            hsv_lower = (15, 80, 80)
        if hsv_upper is None:
            hsv_upper = (40, 255, 255)

        lower = np.array(hsv_lower, dtype=np.uint8)
        upper = np.array(hsv_upper, dtype=np.uint8)
        mask = cv.inRange(hsv, lower, upper)

    # filter out dark/brown regions by brightness/lightness thresholds
    # require both HSV value and LAB lightness to be above thresholds
    bright_mask = (V_channel >= 170) & (L_channel >= 140)
    bright_mask = bright_mask.astype('uint8') * 255

    # combine with color mask/backproj
    mask = cv.bitwise_and(mask, bright_mask)

    # morphological cleanup
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel, iterations=1)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel, iterations=1)

    # find contours and filter small ones
    contours, _ = cv.findContours(mask.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    filtered = []
    for c in contours:
        area = cv.contourArea(c)
        if area < min_area:
            continue

        # compute mean V (brightness) inside contour to reject dark/brown blobs
        mask_c = np.zeros_like(mask)
        cv.drawContours(mask_c, [c], -1, 255, -1)
        # compute mean on V channel using mask
        mean_val = cv.mean(V_channel, mask=mask_c)[0]
        if mean_val < 150:
            continue

        filtered.append(c)

    contours = sorted(filtered, key=cv.contourArea, reverse=True)

    # optionally draw mask onto original frame
    masked = cv.bitwise_and(frame, frame, mask=mask)

    # build bounding-box list similar to HandDetectionModel.get_boxes()
    boxes = []
    for c in contours:
        x, y, w, h = cv.boundingRect(c)
        cx = int(x + w / 2)
        cy = int(y + h / 2)
        boxes.append({
            "box": [int(x), int(y), int(w), int(h)],  # x, y, w, h
            "center": [cx, cy],
            "area": int(w * h),
            "score": 1.0,  # no confidence available here, set a default
        })

    # return boxes along with existing outputs
    return mask, masked, contours, boxes


def draw_contours_and_boxes(frame: np.ndarray, contours: List[np.ndarray], color=(0, 255, 255)) -> np.ndarray:
    """Draw contours and bounding boxes over a copy of `frame`.

    Returns an annotated copy; original frame is not modified.
    """
    out = frame.copy()
    for c in contours:
        x, y, w, h = cv.boundingRect(c)
        cv.rectangle(out, (x, y), (x + w, y + h), color, 2)
        # draw contour outline
        cv.drawContours(out, [c], -1, color, 1)
    return out


# Example usage:
#
# import cv2 as cv
# from utils import extract_yellow_mask, draw_contours_and_boxes
#
# cap = cv.VideoCapture('my_video.mp4')
# ret, frame = cap.read()
# mask, masked, contours = extract_yellow_mask(frame)
# annotated = draw_contours_and_boxes(frame, contours)
# cv.imshow('annotated', annotated)
# cv.imshow('mask', mask)
# cv.waitKey(0)
