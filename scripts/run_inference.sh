#!/bin/bash
# =============================================================================
# Run Security Monitoring
# =============================================================================
# Deskripsi: Jalankan security monitoring (motion, intrusion, loitering)
# Penggunaan: ./scripts/run_inference.sh --source 0
# =============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

SOURCE="0"
MODEL="yolov8n.pt"
ENABLE_MOTION=true
ENABLE_INTRUSION=true
ENABLE_LOITERING=true
LOITER_THRESHOLD=30
SHOW=true
SAVE=false
OUTPUT_DIR="outputs"

while [[ $# -gt 0 ]]; do
    case $1 in
        --source|-s)
            SOURCE="$2"
            shift 2
            ;;
        --model)
            MODEL="$2"
            shift 2
            ;;
        --no-motion)
            ENABLE_MOTION=false
            shift
            ;;
        --no-intrusion)
            ENABLE_INTRUSION=false
            shift
            ;;
        --no-loitering)
            ENABLE_LOITERING=false
            shift
            ;;
        --loiter-time)
            LOITER_THRESHOLD="$2"
            shift 2
            ;;
        --no-show)
            SHOW=false
            shift
            ;;
        --save)
            SAVE=true
            shift
            ;;
        --output|-o)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --source, -s PATH   Input source (0=webcam, video file)"
            echo "  --model PATH        YOLO model path"
            echo "  --no-motion         Disable motion detection"
            echo "  --no-intrusion      Disable intrusion detection"
            echo "  --no-loitering      Disable loitering detection"
            echo "  --loiter-time N     Loitering threshold seconds"
            echo "  --no-show           Don't show window"
            echo "  --save              Save output video"
            echo ""
            echo "Controls:"
            echo "  q - Quit"
            echo "  r - Reset background"
            echo "  z - Add zone (click 4 points)"
            echo "  c - Clear zones"
            echo "  s - Screenshot"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown: $1${NC}"
            exit 1
            ;;
    esac
done

echo -e "${GREEN}=== Security Monitoring ===${NC}"
echo ""
echo "Configuration:"
echo "  Source:   $SOURCE"
echo "  Motion:   $ENABLE_MOTION"
echo "  Intrusion: $ENABLE_INTRUSION"
echo "  Loitering: $ENABLE_LOITERING"
echo ""

mkdir -p "$OUTPUT_DIR"

echo -e "${YELLOW}Starting monitoring...${NC}"
echo "Press 'q' to quit"
echo ""

python << 'PYTHON_SCRIPT'
import cv2
import numpy as np
import sys
import time
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, 'src')

# Config
source = "$SOURCE"
model_path = "$MODEL"
enable_motion = $( [ "$ENABLE_MOTION" = true ] && echo "True" || echo "False" )
enable_intrusion = $( [ "$ENABLE_INTRUSION" = true ] && echo "True" || echo "False" )
enable_loitering = $( [ "$ENABLE_LOITERING" = true ] && echo "True" || echo "False" )
loiter_threshold = $LOITER_THRESHOLD
show_window = $( [ "$SHOW" = true ] && echo "True" || echo "False" )
save_output = $( [ "$SAVE" = true ] && echo "True" || echo "False" )
output_dir = Path("$OUTPUT_DIR")


class SimpleMotionDetector:
    """Background subtraction based motion detection"""

    def __init__(self):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=True
        )
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, frame):
        fg_mask = self.bg_subtractor.apply(frame)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        regions = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 500:
                x, y, w, h = cv2.boundingRect(cnt)
                regions.append((x, y, w, h, area))

        return fg_mask, regions

    def reset(self):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2()


class SimpleTracker:
    """Simple centroid tracker for loitering detection"""

    def __init__(self, loiter_threshold=30):
        self.tracks = {}
        self.next_id = 0
        self.loiter_threshold = loiter_threshold

    def update(self, detections):
        current_time = time.time()
        alerts = []

        # Simple matching by distance
        input_centroids = []
        for bbox in detections:
            cx = (bbox[0] + bbox[2]) // 2
            cy = (bbox[1] + bbox[3]) // 2
            input_centroids.append((cx, cy, bbox))

        if not self.tracks:
            for cx, cy, bbox in input_centroids:
                self.tracks[self.next_id] = {
                    'centroid': (cx, cy),
                    'bbox': bbox,
                    'first_seen': current_time,
                    'positions': [(cx, cy)],
                    'is_loitering': False
                }
                self.next_id += 1
            return alerts

        # Match tracks
        matched = set()
        for i, (cx, cy, bbox) in enumerate(input_centroids):
            best_match = None
            best_dist = 100

            for tid, track in self.tracks.items():
                if tid in matched:
                    continue
                dist = np.sqrt((cx - track['centroid'][0])**2 + (cy - track['centroid'][1])**2)
                if dist < best_dist:
                    best_dist = dist
                    best_match = tid

            if best_match is not None:
                matched.add(best_match)
                self.tracks[best_match]['centroid'] = (cx, cy)
                self.tracks[best_match]['bbox'] = bbox
                self.tracks[best_match]['positions'].append((cx, cy))
                if len(self.tracks[best_match]['positions']) > 50:
                    self.tracks[best_match]['positions'] = self.tracks[best_match]['positions'][-50:]

                # Check loitering
                duration = current_time - self.tracks[best_match]['first_seen']
                if duration > self.loiter_threshold:
                    # Check movement
                    positions = self.tracks[best_match]['positions']
                    if len(positions) > 2:
                        movement = sum(np.sqrt((positions[i][0]-positions[i-1][0])**2 +
                                               (positions[i][1]-positions[i-1][1])**2)
                                      for i in range(1, len(positions)))
                        if movement / len(positions) < 5:  # Low movement
                            self.tracks[best_match]['is_loitering'] = True
                            alerts.append({
                                'track_id': best_match,
                                'duration': duration,
                                'bbox': bbox
                            })
            else:
                # New track
                self.tracks[self.next_id] = {
                    'centroid': (cx, cy),
                    'bbox': bbox,
                    'first_seen': current_time,
                    'positions': [(cx, cy)],
                    'is_loitering': False
                }
                self.next_id += 1

        # Remove old tracks
        to_remove = [tid for tid in self.tracks if tid not in matched]
        for tid in to_remove:
            del self.tracks[tid]

        return alerts

    def get_tracks(self):
        return self.tracks


def main():
    # Open video
    if source == "0" or source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open {source}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    print(f"Video: {w}x{h} @ {fps:.1f}fps")

    # Video writer
    writer = None
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(
            str(output_dir / 'security_output.mp4'),
            fourcc, fps, (w, h)
        )

    # Load detector
    detector = None
    try:
        from ultralytics import YOLO
        detector = YOLO(model_path)
        print(f"Loaded: {model_path}")
    except:
        print("YOLO not available, motion detection only")

    # Initialize detectors
    motion_detector = SimpleMotionDetector() if enable_motion else None
    tracker = SimpleTracker(loiter_threshold) if enable_loitering else None

    # Zones for intrusion
    zones = []
    zone_points = []
    adding_zone = False

    def mouse_callback(event, x, y, flags, param):
        nonlocal zone_points, adding_zone, zones
        if adding_zone and event == cv2.EVENT_LBUTTONDOWN:
            zone_points.append((x, y))
            if len(zone_points) == 4:
                zones.append(np.array(zone_points, dtype=np.int32))
                zone_points = []
                adding_zone = False
                print(f"Zone added. Total zones: {len(zones)}")

    if show_window:
        cv2.namedWindow('Security Monitor')
        cv2.setMouseCallback('Security Monitor', mouse_callback)

    fps_counter = []
    alerts = []

    while True:
        ret, frame = cap.read()
        if not ret:
            if not source.isdigit():
                break
            continue

        start_time = time.time()
        display_frame = frame.copy()

        # Detect persons
        person_bboxes = []
        if detector:
            results = detector(frame, classes=[0], conf=0.5, verbose=False)[0]
            if results.boxes is not None:
                for box in results.boxes:
                    bbox = tuple(box.xyxy[0].cpu().numpy().astype(int))
                    person_bboxes.append(bbox)
                    # Draw person box
                    cv2.rectangle(display_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]),
                                 (0, 255, 0), 2)

        # Motion detection
        motion_level = "None"
        if motion_detector:
            fg_mask, motion_regions = motion_detector.detect(frame)
            total_area = sum(r[4] for r in motion_regions)
            if total_area > 50000:
                motion_level = "HIGH"
            elif total_area > 10000:
                motion_level = "MEDIUM"
            elif total_area > 0:
                motion_level = "LOW"

            # Draw motion
            for x, y, mw, mh, area in motion_regions:
                cv2.rectangle(display_frame, (x, y), (x+mw, y+mh), (0, 255, 255), 1)

        # Intrusion detection
        intrusion_alerts = []
        for i, zone in enumerate(zones):
            # Draw zone
            cv2.polylines(display_frame, [zone], True, (255, 0, 0), 2)

            # Check if any person is in zone
            for bbox in person_bboxes:
                cx = (bbox[0] + bbox[2]) // 2
                cy = (bbox[1] + bbox[3]) // 2
                if cv2.pointPolygonTest(zone, (cx, cy), False) >= 0:
                    intrusion_alerts.append(f"Zone {i+1}")
                    cv2.fillPoly(display_frame, [zone], (0, 0, 128))

        # Loitering detection
        loiter_alerts = []
        if tracker:
            loiter_alerts = tracker.update(person_bboxes)
            tracks = tracker.get_tracks()

            for tid, track in tracks.items():
                bbox = track['bbox']
                duration = time.time() - track['first_seen']

                if track['is_loitering']:
                    color = (0, 0, 255)
                    label = f"LOITER #{tid} ({duration:.0f}s)"
                else:
                    color = (0, 200, 0)
                    label = f"#{tid} ({duration:.0f}s)"

                cv2.rectangle(display_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
                cv2.putText(display_frame, label, (bbox[0], bbox[1]-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                # Draw trail
                if len(track['positions']) > 1:
                    pts = np.array(track['positions'], dtype=np.int32)
                    cv2.polylines(display_frame, [pts], False, color, 1)

        # Draw info panel
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (10, 10), (280, 160), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0, display_frame)

        cv2.putText(display_frame, "SECURITY MONITOR", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Motion status
        motion_colors = {'None': (128, 128, 128), 'LOW': (0, 255, 0),
                        'MEDIUM': (0, 255, 255), 'HIGH': (0, 0, 255)}
        cv2.putText(display_frame, f"Motion: {motion_level}", (20, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, motion_colors[motion_level], 1)

        cv2.putText(display_frame, f"Persons: {len(person_bboxes)}", (20, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.putText(display_frame, f"Zones: {len(zones)}", (20, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Alerts
        alert_text = ""
        if intrusion_alerts:
            alert_text = f"INTRUSION: {', '.join(intrusion_alerts)}"
        elif loiter_alerts:
            alert_text = f"LOITERING: {len(loiter_alerts)} detected"

        if alert_text:
            cv2.putText(display_frame, alert_text[:40], (20, 135),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # FPS
        elapsed = time.time() - start_time
        fps_counter.append(1.0 / (elapsed + 1e-6))
        if len(fps_counter) > 30:
            fps_counter = fps_counter[-30:]
        current_fps = sum(fps_counter) / len(fps_counter)
        cv2.putText(display_frame, f"FPS: {current_fps:.1f}", (w - 80, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Controls hint
        hint = "q:quit r:reset z:add_zone c:clear s:save"
        if adding_zone:
            hint = f"Click 4 points for zone ({len(zone_points)}/4)"
        cv2.putText(display_frame, hint, (10, h - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

        # Draw zone being added
        if zone_points:
            for i, pt in enumerate(zone_points):
                cv2.circle(display_frame, pt, 5, (0, 255, 255), -1)
                if i > 0:
                    cv2.line(display_frame, zone_points[i-1], pt, (0, 255, 255), 2)

        # Save
        if writer:
            writer.write(display_frame)

        # Display
        if show_window:
            cv2.imshow('Security Monitor', display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('r'):
                if motion_detector:
                    motion_detector.reset()
                print("Background reset")
            elif key == ord('z'):
                adding_zone = True
                zone_points = []
                print("Click 4 points to define zone")
            elif key == ord('c'):
                zones = []
                print("Zones cleared")
            elif key == ord('s'):
                path = output_dir / f"security_{int(time.time())}.jpg"
                cv2.imwrite(str(path), display_frame)
                print(f"Saved: {path}")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print("\nSession ended")


if __name__ == '__main__':
    main()
PYTHON_SCRIPT

echo ""
echo -e "${GREEN}=== Monitoring Complete! ===${NC}"
