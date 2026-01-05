import os
import sys

# Add src directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import HandDetectionModel
import cv2 as cv


def main():
    # Get project root directory (parent of src/)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Load the video for inference
    video_path = os.path.join(project_root, 'data', 'challenge_hands', 'tarefas_cima.mp4')
    
    cap = cv.VideoCapture(video_path)

    # Initialize the hand detection model
    hand_detector = HandDetectionModel(video_path)

    if not cap.isOpened():
        print(f"Failed to load video: {video_path}")
        return

    while True:
        success, frame = cap.read()
        t = cap.get(cv.CAP_PROP_POS_MSEC)
        if not success:
            break
        
        # Perform object tracking and analyse results
        hand_detector.track(frame, t)

        # Wait for key press to exit
        if cv.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()


if __name__ == "__main__":
    main()