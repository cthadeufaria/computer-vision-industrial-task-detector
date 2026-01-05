# Computer Vision Industrial Task Detector

A Computer Vision / AI / Machine Learning system for detecting and classifying key moments in manual or semi-automated industrial operations. The project targets **task recognition** and **performance analysis** in a smart factory context.

## Overview

This system uses computer vision to analyze video footage of industrial operations and automatically detect:
- When an operator picks up a piece
- When a probe is inserted/removed from a piece
- When marking operations are performed on a piece
- When the operator places the piece in a box

It also calculates real-time statistics including average operation times, operation counts, and probing/marking frequencies.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        VIDEO INPUT                                   │
│                   (Industrial operation footage)                     │
└─────────────────────────────────────┬───────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     HAND DETECTION (YOLO)                            │
│    Fine-tuned YOLOv3-tiny model detects hands in each frame         │
└─────────────────────────────────────┬───────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    CENTROID TRACKING                                 │
│    Tracks hand positions (centroids) over 60-frame sliding window   │
└─────────────────────────────────────┬───────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│               INTER-HAND DISTANCE ANALYSIS                           │
│    Monitors distance between hands with Savitzky-Golay smoothing    │
└─────────────────────────────────────┬───────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                RULE-BASED CLASSIFICATION                             │
│    Detects local maxima/minima in distance signal to classify:      │
│    - Probe insertion/removal (distance < 375px)                     │
│    - Marking operations (distance > 400px)                          │
└─────────────────────────────────────┬───────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    VISUALIZATION & STATISTICS                        │
│    Real-time overlay showing states, counts, and timing metrics     │
└─────────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
computer-vision-industrial-task-detector/
├── src/
│   ├── main.py          # Entry point - video loading and main loop
│   ├── model.py         # HandDetectionModel class with YOLO + classification
│   ├── hands.py         # Hand state machine (holding, probing, marking states)
│   ├── cfg.py           # Configuration flags for training/inference modes
│   ├── utils.py         # Color-based segmentation utilities (alternative approach)
│   └── explore.py       # Dataset exploration/visualization tool
├── data/
│   └── challenge_hands/ # Dataset folder (extract from challenge_hands.zip)
│       ├── data.yaml    # YOLO dataset configuration
│       ├── train/       # Training images and labels
│       └── tarefas_cima.mp4  # Example video for inference
├── runs/
│   ├── detect/
│   │   └── hand_detector_tiny/weights/best.pt  # Fine-tuned YOLO weights
│   └── classify/
│       └── kmeans_models/  # K-means models (optional, not recommended)
├── requirements.txt     # Python dependencies
├── LICENSE             # MIT License
└── README.md           # This file
```

## Quick Start

### 1. Clone and Set Up Environment

```bash
git clone <repository-url>
cd computer-vision-industrial-task-detector
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download and Extract Dataset

Download `challenge_hands.zip` from [Google Drive](https://drive.google.com/file/d/1dn3ketlQHi6s2pX5Lb2Va65djP6bFLwy/view?usp=sharing) and extract it:

```bash
unzip challenge_hands.zip -d data/
```

This should create `data/challenge_hands/` with:
- `data.yaml` - YOLO dataset configuration
- `train/` - Training images and labels
- `tarefas_cima.mp4` - Example video

### 3. Run Inference

```bash
python src/main.py
```

Press `q` to quit the video playback.

## Configuration (`src/cfg.py`)

| Flag | Default | Description |
|------|---------|-------------|
| `train_YOLO_model` | `False` | Set `True` to fine-tune YOLO on the dataset |
| `fit_kmeans_model` | `False` | Set `True` to train K-means classifier (not recommended) |
| `kmeans_inference` | `False` | Set `True` to use K-means for classification |
| `rule_based_inference` | `True` | **Recommended** - Use rule-based classifier |

## How the Detection Works

### Hand Detection
The system uses a fine-tuned **YOLOv3-tiny** model to detect hands with yellow gloves in each video frame. The model outputs bounding boxes for detected hands.

### Centroid Tracking
For each detected hand, the centroid (center point) is calculated and stored in a sliding window of the last 60 frames (~2 seconds at 30fps).

### Working Area Definition
The frame is divided into regions:
- **Upper 2/3**: The "reaching" zone where the operator picks up pieces
- **Lower 1/3**: The "working" zone where operations are performed

### Distance-Based Event Detection
When both hands are visible in the working zone, the system:
1. Computes the Euclidean distance between hand centroids
2. Applies Savitzky-Golay smoothing (window=10, order=5)
3. Detects peaks (local maxima) and troughs (local minima)
4. Classifies events based on distance thresholds:

| Event | Distance Pattern |
|-------|-----------------|
| Probe Insertion | Maxima < 375px (hands moving together) |
| Probe Removal | Minima < 300px after insertion |
| Marking | Minima > 400px (hands apart) |

### State Machine
The `Hand` class tracks:
- `holding` - Is the hand holding a piece?
- `inserting_probe` / `removing_probe` - Probe state
- `marking` - Is a marking operation in progress?
- Statistics: operation times, counts, etc.

## Real-Time Display

The system shows an overlay with:
- **Holding**: Whether a piece is being held
- **Inserting Probe**: Probe insertion detected
- **Removing Probe**: Probe removal detected
- **Marking Piece**: Marking operation detected
- **Probing Count**: Total probe operations
- **Marking Count**: Total marking operations
- **Avg Operation Time**: Average time per complete operation
- **Operations Performed**: Total completed operations

A separate matplotlib window shows the inter-hand distance over time.

## Alternative Approaches (in `utils.py`)

The `utils.py` file contains a **color-based detection** alternative using:
- HSV color segmentation for yellow gloves
- Morphological operations for noise reduction
- Contour detection for hand localization

This approach is lighter but less robust than YOLO.

## Dependencies

Key packages:
- `ultralytics` - YOLO implementation
- `opencv-python` - Video/image processing
- `torch` / `torchvision` - Deep learning backend
- `scipy` - Signal processing (smoothing, peak detection)
- `tslearn` - Time series K-means (optional)
- `matplotlib` - Real-time plotting
- `numpy` - Numerical operations

## Training Your Own Model

To fine-tune YOLO on new data:

1. Prepare labeled data in YOLO format under `data/challenge_hands/train/`
2. Update `data/challenge_hands/data.yaml` with class names and paths
3. Set `train_YOLO_model = True` in `src/cfg.py`
4. Run `python src/main.py`

The trained weights will be saved to `runs/detect/hand_detector_tiny/weights/best.pt`

## Caveats and Limitations

- The rule-based classifier was tuned for the specific example video
- Distance thresholds may need adjustment for different camera angles/positions
- K-means approach was tested but found unreliable for this use case
- Requires consistent lighting for reliable hand detection

## References

- [Ultralytics YOLO Documentation](https://docs.ultralytics.com/modes/train/)
- [PyTorch Hub - YOLOv5](https://pytorch.org/hub/ultralytics_yolov5/)
- [Kinematics Motion Diagram Tutorial](https://daweet.github.io/blog/2020/05/12/Python-Kinematics-Motion-Diagram-Tutorial)

## License

MIT License - Copyright 2025
