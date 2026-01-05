import os
import cv2 as cv
import pandas as pd
import glob

# Get project root directory (parent of src/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# load image
def load_image(path):
    img = cv.imread(path)
    
    if img is None:
        print(f"Failed to load image: {path}")
        raise SystemExit(1)
    
    return img

# read labels (YOLO format: class x_center y_center width height) normalized [0..1]
def read_labels(path):
    try:
        df = pd.read_csv(path, header=None, sep=r"\s+", engine="python")
    except Exception as e:
        print(f"Failed to read label file: {path}: {e}")
        raise

    if df.shape[0] == 0:
        print("No labels in file")
        raise SystemExit(0)
    
    return df

def draw_bbox(img, df):
    # use first object (row 0)
    for i in range(len(df)):
        row = df.iloc[i].astype(float)  # TODO: handle multiple rows
        cls_id = int(row[i])
        xc, yc, w, h = row[1], row[2], row[3], row[4]

        H, W = img.shape[:2]
        # convert normalized YOLO coords to pixel coordinates (xmin,ymin,xmax,ymax)
        x1 = int((xc - w / 2) * W)
        y1 = int((yc - h / 2) * H)
        x2 = int((xc + w / 2) * W)
        y2 = int((yc + h / 2) * H)

        # clamp
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W - 1, x2), min(H - 1, y2)

        cv.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)

    try:
        cv.imshow('Image', img)
        cv.waitKey(0)
        cv.destroyAllWindows()
    except Exception as e:
        print('Unable to show image (likely headless environment):', e)


IMG_PATHS = glob.glob(os.path.join(PROJECT_ROOT, "data", "challenge_hands", "train", "images", "*.jpg"))
# LBL_PATHS = glob.glob("./challenge_hands/train/labels/*.txt")

for img_path in IMG_PATHS:
    lbl_path = img_path.replace("images", "labels").replace(".jpg", ".txt")
    img = load_image(img_path)
    df = read_labels(lbl_path)
    print(img_path, lbl_path)
    draw_bbox(img, df)