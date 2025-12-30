#!/usr/bin/env python3
"""
Edge AI Security - PC Inference Test
Person detection with tracking and intrusion detection
"""

import cv2
import numpy as np
import time
import argparse
import os
import sys
from collections import defaultdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

try:
    import onnxruntime as ort
except ImportError:
    print("Error: onnxruntime not installed. Run: pip install onnxruntime-gpu")
    sys.exit(1)


class SimpleTracker:
    """Simple centroid-based tracker"""
    def __init__(self, max_disappeared=30):
        self.next_id = 0
        self.objects = {}
        self.disappeared = defaultdict(int)
        self.max_disappeared = max_disappeared

    def register(self, centroid):
        self.objects[self.next_id] = centroid
        self.disappeared[self.next_id] = 0
        self.next_id += 1
        return self.next_id - 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, centroids):
        if len(centroids) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        if len(self.objects) == 0:
            for centroid in centroids:
                self.register(centroid)
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            D = np.zeros((len(object_centroids), len(centroids)))
            for i, oc in enumerate(object_centroids):
                for j, c in enumerate(centroids):
                    D[i, j] = np.linalg.norm(np.array(oc) - np.array(c))

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > 100:
                    continue

                object_id = object_ids[row]
                self.objects[object_id] = centroids[col]
                self.disappeared[object_id] = 0

                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(len(object_centroids))) - used_rows
            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            unused_cols = set(range(len(centroids))) - used_cols
            for col in unused_cols:
                self.register(centroids[col])

        return self.objects


class SecurityDetector:
    def __init__(self, model_path, conf_threshold=0.5):
        self.conf_threshold = conf_threshold
        self.input_size = (640, 640)
        self.tracker = SimpleTracker()

        # Intrusion zones
        self.zones = []
        self.intrusion_alerts = []

        self._load_model(model_path)

    def _load_model(self, model_path):
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        print(f"Model loaded: {model_path}")
        print(f"Using providers: {self.session.get_providers()}")

    def add_zone(self, points, name="Zone"):
        """Add intrusion detection zone"""
        self.zones.append({'points': np.array(points), 'name': name})
        print(f"Added zone: {name}")

    def preprocess(self, image):
        h, w = image.shape[:2]
        scale = min(self.input_size[0] / h, self.input_size[1] / w)
        new_h, new_w = int(h * scale), int(w * scale)

        resized = cv2.resize(image, (new_w, new_h))
        pad_h = (self.input_size[0] - new_h) // 2
        pad_w = (self.input_size[1] - new_w) // 2

        padded = np.full((self.input_size[0], self.input_size[1], 3), 114, dtype=np.uint8)
        padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized

        blob = padded.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[np.newaxis, ...]

        return blob, scale, pad_h, pad_w

    def detect_persons(self, image):
        """Detect persons in image"""
        blob, scale, pad_h, pad_w = self.preprocess(image)
        outputs = self.session.run(None, {self.input_name: blob})

        predictions = outputs[0][0].T
        boxes = predictions[:, :4]
        scores = predictions[:, 4:]

        # Person class (COCO class 0)
        person_scores = scores[:, 0]
        mask = person_scores > self.conf_threshold

        boxes = boxes[mask]
        person_scores = person_scores[mask]

        if len(boxes) == 0:
            return []

        h, w = image.shape[:2]
        x_center, y_center, width, height = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = (x_center - width / 2 - pad_w) / scale
        y1 = (y_center - height / 2 - pad_h) / scale
        x2 = (x_center + width / 2 - pad_w) / scale
        y2 = (y_center + height / 2 - pad_h) / scale

        x1 = np.clip(x1, 0, w)
        y1 = np.clip(y1, 0, h)
        x2 = np.clip(x2, 0, w)
        y2 = np.clip(y2, 0, h)

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        indices = cv2.dnn.NMSBoxes(boxes_xyxy.tolist(), person_scores.tolist(), self.conf_threshold, 0.45)

        results = []
        for i in indices:
            idx = i[0] if isinstance(i, (list, np.ndarray)) else i
            cx = (x1[idx] + x2[idx]) / 2
            cy = (y1[idx] + y2[idx]) / 2
            results.append({
                'bbox': [int(x1[idx]), int(y1[idx]), int(x2[idx]), int(y2[idx])],
                'score': float(person_scores[idx]),
                'centroid': (int(cx), int(cy))
            })

        return results

    def check_intrusion(self, detections):
        """Check if any detection is in intrusion zone"""
        intrusions = []
        for det in detections:
            cx, cy = det['centroid']
            for zone in self.zones:
                if cv2.pointPolygonTest(zone['points'], (cx, cy), False) >= 0:
                    intrusions.append({
                        'detection': det,
                        'zone': zone['name']
                    })
        return intrusions

    def process_frame(self, frame):
        """Process frame with detection and tracking"""
        detections = self.detect_persons(frame)

        # Update tracker
        centroids = [d['centroid'] for d in detections]
        tracked_objects = self.tracker.update(centroids)

        # Check intrusions
        intrusions = self.check_intrusion(detections)

        return detections, tracked_objects, intrusions

    def draw_results(self, frame, detections, tracked_objects, intrusions):
        """Draw detection and tracking results"""
        # Draw zones
        for zone in self.zones:
            cv2.polylines(frame, [zone['points']], True, (0, 255, 255), 2)
            M = cv2.moments(zone['points'])
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                cv2.putText(frame, zone['name'], (cx - 30, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Draw detections
        for det in detections:
            x1, y1, x2, y2 = det['bbox']

            is_intruder = any(i['detection'] == det for i in intrusions)
            color = (0, 0, 255) if is_intruder else (0, 255, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw tracked IDs
        for object_id, centroid in tracked_objects.items():
            cv2.circle(frame, centroid, 5, (255, 0, 0), -1)
            cv2.putText(frame, f"ID:{object_id}", (centroid[0] - 10, centroid[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # Draw alert if intrusion
        if intrusions:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 255), -1)
            cv2.putText(frame, f"INTRUSION ALERT! {len(intrusions)} person(s) in restricted zone",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        return frame


def main():
    parser = argparse.ArgumentParser(description='Security Detection Inference Test')
    parser.add_argument('--model', type=str,
                        default=os.path.join(PROJECT_ROOT, 'models/onnx/yolov8n_person.onnx'),
                        help='Path to ONNX model')
    parser.add_argument('--source', type=str, default='0',
                        help='Video source (0 for webcam, or video file path)')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--save', action='store_true', help='Save output video')
    parser.add_argument('--no-display', action='store_true', help='Disable display')
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Error: Model not found at {args.model}")
        return

    detector = SecurityDetector(args.model, conf_threshold=args.conf)

    # Open video source
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open video source {args.source}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30

    print(f"Video source: {args.source} ({w}x{h} @ {fps_video:.1f} FPS)")

    # Add default intrusion zone (center of frame)
    zone_points = np.array([
        [w//4, h//4],
        [3*w//4, h//4],
        [3*w//4, 3*h//4],
        [w//4, 3*h//4]
    ])
    detector.add_zone(zone_points, "Restricted Area")

    writer = None
    if args.save:
        output_path = 'output_security.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps_video, (w, h))
        print(f"Saving output to: {output_path}")

    print("\nStarting inference... Press 'q' to quit")
    print("-" * 50)

    fps_counter = []
    intrusion_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        detections, tracked, intrusions = detector.process_frame(frame)

        if intrusions:
            intrusion_count += 1

        frame = detector.draw_results(frame, detections, tracked, intrusions)

        fps = 1.0 / (time.time() - start_time)
        fps_counter.append(fps)
        if len(fps_counter) > 30:
            fps_counter.pop(0)
        avg_fps = sum(fps_counter) / len(fps_counter)

        cv2.putText(frame, f'FPS: {avg_fps:.1f}', (10, h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f'Tracked: {len(tracked)}', (10, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if writer:
            writer.write(frame)

        if not args.no_display:
            cv2.imshow('Security Monitor Test', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print(f"\nTotal intrusion alerts: {intrusion_count}")


if __name__ == '__main__':
    main()
