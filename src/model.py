import os
from ultralytics import YOLO
import cfg
from hands import Hand
import cv2 as cv
from tslearn.clustering import TimeSeriesKMeans
import numpy as np
import math
from scipy.signal import savgol_filter
from scipy.signal import find_peaks

# Get project root directory (parent of src/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class HandDetectionModel:
    def __init__(self, video_path):
        # Instantiate hands object with right hand holding an item and left hand not holding anything
        self.hands = (Hand(holding=True), Hand(holding=False))
        self.maxima = []
        self.minima = []

        # Create structure to save centroids for inference later
        self.centroids = {'right': [], 'left': []}

        if cfg.train_YOLO_model:
            # Load a pre-trained YOLO model from ultralytics package
            # self.model = YOLO('yolov5s.pt')
            self.model = YOLO('yolov3-tinyu.pt')

            # Fine-tune the model for hand detection on the custom dataset
            data_path = os.path.join(PROJECT_ROOT, 'data', 'challenge_hands', 'data.yaml')
            self.fine_tune(data_path=data_path, epochs=10)

        else:
            # Load the fine-tuned model for inference
            weights_path = os.path.join(PROJECT_ROOT, 'runs', 'detect', 'hand_detector_tiny', 'weights', 'best.pt')
            self.model = YOLO(weights_path)

        if cfg.fit_kmeans_model:
            # Train the K-means model
            self.fit_kmeans(video_path)

        kmeans_path = os.path.join(PROJECT_ROOT, 'runs', 'classify', 'kmeans_models', 'hand_kinematic_kmeans_11clusters.json')
        self.kmeans = TimeSeriesKMeans.from_json(kmeans_path)

        # Initialize distance history with expected average for smoothing
        self.dists = [375.] * 12  # 12-dimensional distance history

    def fine_tune(self, data_path, epochs):
        # Fine-tune the model on the labeled dataset
        self.model.train(
            data=data_path, 
            epochs=epochs, 
            imgsz=640, 
            batch=16, 
            name='hand_detector_tiny',
            save=True,
            save_period=1
        )

    def fit_kmeans(self, video_path):
        cap = cv.VideoCapture(video_path)

        # Preprocess the hand trajectories for K-means algorithm
        while True:
            success, frame = cap.read()
            if not success:
                break

            boxes = self.get_boxes(frame)

            # Consider only frames where left and right hands are shown in the frame within a distance threshold
            if boxes.is_track:
                if len(boxes.id) > 1:
                    self.get_centroids(boxes, 10000)  # No length limit during training
                    
                    # Compute euclidean distance between last left and right centroids
                    lx, ly = int(self.centroids['left'][-1][0]), int(self.centroids['left'][-1][1])
                    rx, ry = int(self.centroids['right'][-1][0]), int(self.centroids['right'][-1][1])
                    dist = math.hypot(rx - lx, ry - ly)
                    
                    if dist > 445:
                        for hand in ['right', 'left']:
                            self.centroids[hand].pop()  # Remove last added centroid if distance exceeds threshold

        # Get kinematic derivatives (velocity and acceleration) for hands' centroids        
        kinematic_features = self.compute_features()

        # Train the DTW-K-means model with distinct clusters
        for i in range(12):
            kmeans = TimeSeriesKMeans(
                n_clusters=i+5,
                metric="dtw",
                max_iter=100,
                n_init=5,
                verbose=True,
                random_state=42
            ).fit(kinematic_features)

            kmeans_save_path = os.path.join(PROJECT_ROOT, 'runs', 'classify', 'kmeans_models', f'hand_kinematic_kmeans_{i}clusters.json')
            kmeans.to_json(kmeans_save_path)
            print(f"K-means model with {i+2} clusters training completed.")

        print("K-means model training completed.")

    def normalize(self, data):
        # Normalize
        mean = np.array(data).mean(axis=0)
        std = np.array(data).std(axis=0) + 1e-8
        return (data - mean) / std

    def get_boxes(self, frame):
        # Get bounding boxes info for tracked hands
        results = self.model.track(frame, persist=False, show=False)
        boxes = results[0].boxes

        return boxes

    def track(self, frame, t):
        boxes = self.get_boxes(frame)
        last_action = None

        # Hands states update logic
        if len(boxes.id) > 1:
            self.get_centroids(boxes)

            if not self.hands[1].showing:
                self.hands[1].show_itself()

        else:
            self.hands[1].hide_itself()

            if self.hands[1].holding:
                self.hands[1].release_item(t)

            if not self.hands[0].showing:
                self.hands[0].show_itself()

        if self.hands[1].showing:
            if self.centroids['left'][-1][1] < (720 if frame.shape[0] == 1080 else int(2 * frame.shape[0] / 3)):
                if not self.hands[1].reaching:
                    self.hands[1].reach_piece()

            else:
                if self.hands[1].reaching:
                    self.hands[1].hold_item(t)

                else:
                    if len(self.centroids['left']) > 0 and len(self.centroids['right']) > 0 and cfg.kmeans_inference:
                        actions = self.kmeans.predict(self.compute_features())
                        last_action = actions[-1]

                    elif cfg.rule_based_inference and self.hands[1].holding:
                        maxima, minima = self.get_inflexion_points()

                        if len(maxima) > 0:
                            if self.dists[maxima[-1]] < 375 and not self.hands[1].inserting_probe and not self.hands[1].removing_probe and self.dists[maxima[-1]] != self.hands[1].last_insertion_distance and self.hands[1].last_probe == 2:
                                self.hands[1].insert_probe(t, self.dists[maxima[-1]], 1)

                            if self.dists[maxima[-1]] >= 375 and self.dists[maxima[-1]] < 400 and not self.hands[1].inserting_probe and not self.hands[1].removing_probe and self.dists[maxima[-1]] != self.hands[1].last_insertion_distance and self.hands[1].last_probe == 1:
                                self.hands[1].insert_probe(t, self.dists[maxima[-1]], 2)

                        if len(minima) > 0:
                            if self.dists[minima[-1]] < 300 and self.hands[1].inserting_probe and self.dists[minima[-1]] != self.hands[1].last_remotion_distance and self.hands[1].last_probe == 1:
                                self.hands[1].remove_probe(self.dists[minima[-1]])

                            if self.dists[minima[-1]] < 370 and self.hands[1].inserting_probe and self.dists[minima[-1]] != self.hands[1].last_remotion_distance and self.hands[1].last_probe == 2:
                                self.hands[1].remove_probe(self.dists[minima[-1]])

                            if self.hands[1].removing_probe and self.dists[-1] > self.hands[1].last_insertion_distance:
                                self.hands[1].confirm_probe(t)

                            if self.dists[minima[-1]] > 400 and not self.hands[1].marking and self.dists[minima[-1]] != self.hands[1].last_marking_distance and self.hands[1].last_mark == 2:
                                self.hands[1].mark(t, self.dists[minima[-1]], self.dists[maxima[-1]], 1)

                            if self.hands[1].marking and self.dists[maxima[-1]] > self.hands[1].last_marking_distance and self.dists[maxima[-1]] != self.hands[1].last_marking_distance_max and self.hands[1].last_mark == 1:
                                self.hands[1].marked(t)

                            if self.dists[minima[-1]] > 300 and self.dists[minima[-1]] < 380 and not self.hands[1].marking and self.dists[minima[-1]] != self.hands[1].last_marking_distance and self.hands[1].last_mark == 1:
                                self.hands[1].mark(t, self.dists[minima[-1]], self.dists[maxima[-1]], 2)

                            if self.hands[1].marking and self.dists[-1] > min(self.hands[1].last_marking_distance + 50, 445) and self.hands[1].last_mark == 2: 
                                self.hands[1].marked(t)

        self.visualize(frame, boxes, last_action)

    def get_inflexion_points(self):
        # Compute euclidean distance between last left and right centroids
        lx, ly = int(self.centroids['left'][-1][0]), int(self.centroids['left'][-1][1])
        rx, ry = int(self.centroids['right'][-1][0]), int(self.centroids['right'][-1][1])
        dist = math.hypot(rx - lx, ry - ly)

        # DEBUG: Simple incremental plot of inter-hand distances
        if not hasattr(self, "_dist_plot"):
            import matplotlib.pyplot as plt
            plt.ion()
            fig, ax = plt.subplots()
            line, = ax.plot(self.dists, "-o", markersize=3)
            ax.set(xlabel="Frame", ylabel="Distance (px)", title="Inter-hand Distance (incremental)")
            ax.grid(True)
            self._dist_fig = fig
            self._dist_ax = ax
            self._dist_line = line
            self._dist_plot = True
        else:
            # update existing line
            self._dist_line.set_data(range(len(self.dists)), self.dists)
            self._dist_ax.relim()
            self._dist_ax.autoscale_view()
            self._dist_fig.canvas.draw_idle()
            import matplotlib.pyplot as plt
            plt.pause(0.001)
        # END DEBUG

        if dist <= 445 and self.hands[1].holding:
            self.dists.append(dist)

            d_smooth = savgol_filter(self.dists, window_length=10, polyorder=5)
            maxima, _ = find_peaks(d_smooth)
            minima, _ = find_peaks(-d_smooth)

            return maxima, minima

        return [], []        

    def get_centroids(self, boxes, max_length=60):
        # Calculate centroid of left hand (assuming it's the second detected box)
        self.centroids['left'].append(((boxes.xyxy[1][0] + boxes.xyxy[1][2]) // 2,
                    (boxes.xyxy[1][1] + boxes.xyxy[1][3]) // 2))

        # Calculate centroid of right hand (assuming it's the first detected box always showing on the frame)
        self.centroids['right'].append(((boxes.xyxy[0][0] + boxes.xyxy[0][2]) // 2,
                    (boxes.xyxy[0][1] + boxes.xyxy[0][3]) // 2))

        # Cap centroids history to last 60 frames (2 seconds) entries
        if len(self.centroids['right']) > max_length:
            self.centroids['right'].pop(0)

        if len(self.centroids['left']) > max_length:
            self.centroids['left'].pop(0)

    def visualize(self, frame, boxes, last_action=None):
        # Print debug info for hands state
        print('Left hand:')
        self.hands[1].debug()
        print('Right hand:')
        self.hands[0].debug()
        
        # Draw horizontal line to divide the last third of the frame for reference
        h, w = frame.shape[:2]
        y = 720 if h == 1080 else int(2 * h / 3)
        cv.line(frame, (0, y), (w - 1, y), (0, 0, 255), thickness=2)

        # Draw hands' centroids when both hands area detected
        if len(boxes.id) > 1:
            cv.drawMarker(frame, (int(self.centroids['left'][-1][0]), int(self.centroids['left'][-1][1])), color=(0, 255, 0), markerType=cv.MARKER_CROSS, markerSize=20, thickness=2)
            cv.drawMarker(frame, (int(self.centroids['right'][-1][0]), int(self.centroids['right'][-1][1])), color=(0, 255, 0), markerType=cv.MARKER_CROSS, markerSize=20, thickness=2)

        # Draw a colored box with a class number at the top left indicating the last classified action
        if last_action is not None:
            cv.rectangle(frame, (10, 10), (200, 100), (255, 0, 0), -1)
            cv.putText(frame, f"Action: {last_action}", (20, 50), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Compute euclidean distance between last left and right centroids
            lx, ly = int(self.centroids['left'][-1][0]), int(self.centroids['left'][-1][1])
            rx, ry = int(self.centroids['right'][-1][0]), int(self.centroids['right'][-1][1])
            dist = math.hypot(rx - lx, ry - ly)

            # Show distance on the overlay and near the hands' midpoint
            cv.putText(frame, f"Dist: {dist:.1f}px", (20, 90), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            mx, my = (lx + rx) // 2, (ly + ry) // 2
            cv.putText(frame, f"{dist:.1f}", (mx + 10, my), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Display left-hand debug/info panel
        left = self.hands[1]
        holding = getattr(left, "holding", False)
        inserting = getattr(left, "inserting_probe", False)
        removing = getattr(left, "removing_probe", False)
        marking = getattr(left, "marking", False)
        items = getattr(left, "items_held", 0)
        total_time = getattr(left, "total_time_holding", 0.0)
        avg_hold = (total_time / items) if items else 0.0

        # Background box for readability
        bx0, by0 = 10, 110
        bx1, by1 = 380, 380
        cv.rectangle(frame, (bx0, by0), (bx1, by1), (0, 128, 0), -1)

        # Render lines
        font = cv.FONT_HERSHEY_SIMPLEX
        line_y = by0 + 30
        line_h = 26
        lines = [
            f"Holding: {holding}",
            f"Inserting Probe: {inserting}",
            f"Removing Probe: {removing}",
            f"Marking Piece: {marking}",
            f"Probing Count: {left.probing_count}",
            f"Marking Count: {left.marking_count}",
            f"Avg Operation Time: {avg_hold:.2f}s",
            f"Total Time Probing: {left.total_time_probing:.2f}s",
            f"Total Time Marking: {left.total_time_marking:.2f}s",
            f"Operations Performed: {items}",
        ]
        for i, txt in enumerate(lines):
            cv.putText(frame, txt, (bx0 + 10, line_y + i * line_h), font, 0.6, (255, 255, 255), 2)

        # Show marked frame
        cv.imshow("with centroid", frame)
        cv.waitKey(1)

    def compute_features(self, bins=100):
        # Calulate kinematic features from hand trajectories by differentiating position to get velocity and acceleration
        for hand in ['right', 'left']:
            # Centroids
            trajectories = self.centroids[hand]

            # Compute position, velocity and acceleration vectors
            diffs = np.diff(trajectories, axis=0)

            position = []
            for diff in diffs:
                position.append(math.sqrt(math.pow((diff[0]), 2) + math.pow((diff[1]), 2)))

            position = np.array(position)

            velocity = np.diff(position, axis=0)
            acceleration = np.diff(velocity, axis=0)

            # Turning angles
            angles = []
            dir_angles = []

            for i in range(1, len(position)):
                v1, v2 = position[i-1], position[i]
                cosang = np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2) + 1e-8)
                angles.append(np.arccos(np.clip(cosang, -1, 1)))

                dir_angles.append(np.arctan2(v1, v2))

            angles = np.array(angles)
            dir_angles = np.array(dir_angles)

            # Direction histogram (topology)
            # hist, _ = np.histogram(dir_angles, bins=bins, range=(-np.pi, np.pi), density=True)

            feat = np.concatenate(
                (position[2:].reshape(1,-1), velocity[1:].reshape(1,-1), acceleration[:].reshape(1,-1), angles[1:].reshape(1,-1), dir_angles[1:].reshape(1,-1)), 
                axis=0
            )

            if hand == 'right':
                right_feat = self.normalize(feat.T)
            else:
                left_feat = self.normalize(feat.T)

        return np.concatenate((right_feat, left_feat), axis=1)