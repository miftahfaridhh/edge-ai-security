"""
Loitering Detection
===================
Detect people staying too long in an area
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import time
from collections import defaultdict


@dataclass
class TrackedPerson:
    """Tracked person for loitering detection"""
    track_id: int
    bbox: Tuple[int, int, int, int]
    first_seen: float
    last_seen: float
    positions: List[Tuple[int, int]]
    is_loitering: bool = False


@dataclass
class LoiteringAlert:
    """Loitering alert"""
    track_id: int
    duration: float
    location: Tuple[int, int]
    bbox: Tuple[int, int, int, int]
    timestamp: float


class LoiteringDetector:
    """
    Detect loitering behavior (staying in same area too long)

    Uses simple centroid tracking to follow individuals
    """

    def __init__(
        self,
        loiter_threshold: float = 30.0,
        movement_threshold: float = 50.0,
        max_disappeared: int = 30
    ):
        """
        Initialize loitering detector

        Args:
            loiter_threshold: Seconds before loitering alert
            movement_threshold: Minimum movement (pixels) to not be loitering
            max_disappeared: Frames before removing track
        """
        self.loiter_threshold = loiter_threshold
        self.movement_threshold = movement_threshold
        self.max_disappeared = max_disappeared

        self.tracked_persons: Dict[int, TrackedPerson] = {}
        self.next_id = 0
        self.disappeared: Dict[int, int] = {}
        self.alerts: List[LoiteringAlert] = []

    def update(
        self,
        detections: List[Tuple[int, int, int, int]]
    ) -> List[LoiteringAlert]:
        """
        Update tracker with new detections

        Args:
            detections: List of (x1, y1, x2, y2) bounding boxes

        Returns:
            List of loitering alerts
        """
        current_time = time.time()
        alerts = []

        if len(detections) == 0:
            # Mark all as disappeared
            for track_id in list(self.disappeared.keys()):
                self.disappeared[track_id] += 1
                if self.disappeared[track_id] > self.max_disappeared:
                    self._remove_track(track_id)
            return alerts

        # Get centroids
        input_centroids = []
        for bbox in detections:
            cx = (bbox[0] + bbox[2]) // 2
            cy = (bbox[1] + bbox[3]) // 2
            input_centroids.append((cx, cy, bbox))

        # If no existing tracks, register all
        if len(self.tracked_persons) == 0:
            for (cx, cy, bbox) in input_centroids:
                self._register(bbox, current_time)
            return alerts

        # Match existing tracks to new detections
        track_ids = list(self.tracked_persons.keys())
        track_centroids = []
        for tid in track_ids:
            positions = self.tracked_persons[tid].positions
            if positions:
                track_centroids.append(positions[-1])
            else:
                bbox = self.tracked_persons[tid].bbox
                track_centroids.append(((bbox[0]+bbox[2])//2, (bbox[1]+bbox[3])//2))

        # Calculate distances
        D = np.zeros((len(track_centroids), len(input_centroids)))
        for i, tc in enumerate(track_centroids):
            for j, (cx, cy, _) in enumerate(input_centroids):
                D[i, j] = np.sqrt((tc[0] - cx)**2 + (tc[1] - cy)**2)

        # Match using Hungarian algorithm (simple greedy for now)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)

        used_rows = set()
        used_cols = set()

        for row in rows:
            if row in used_rows:
                continue

            col = cols[row]
            if col in used_cols:
                continue

            if D[row, col] > 100:  # Max distance threshold
                continue

            track_id = track_ids[row]
            cx, cy, bbox = input_centroids[col]

            # Update track
            self._update_track(track_id, bbox, (cx, cy), current_time)

            # Check for loitering
            alert = self._check_loitering(track_id, current_time)
            if alert:
                alerts.append(alert)

            used_rows.add(row)
            used_cols.add(col)
            self.disappeared[track_id] = 0

        # Handle unmatched tracks
        for row in range(len(track_centroids)):
            if row not in used_rows:
                track_id = track_ids[row]
                self.disappeared[track_id] = self.disappeared.get(track_id, 0) + 1
                if self.disappeared[track_id] > self.max_disappeared:
                    self._remove_track(track_id)

        # Register new detections
        for col in range(len(input_centroids)):
            if col not in used_cols:
                cx, cy, bbox = input_centroids[col]
                self._register(bbox, current_time)

        self.alerts.extend(alerts)
        return alerts

    def _register(self, bbox: Tuple, timestamp: float):
        """Register new track"""
        cx = (bbox[0] + bbox[2]) // 2
        cy = (bbox[1] + bbox[3]) // 2

        self.tracked_persons[self.next_id] = TrackedPerson(
            track_id=self.next_id,
            bbox=bbox,
            first_seen=timestamp,
            last_seen=timestamp,
            positions=[(cx, cy)]
        )
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def _update_track(
        self,
        track_id: int,
        bbox: Tuple,
        centroid: Tuple[int, int],
        timestamp: float
    ):
        """Update existing track"""
        person = self.tracked_persons[track_id]
        person.bbox = bbox
        person.last_seen = timestamp
        person.positions.append(centroid)

        # Keep only recent positions
        if len(person.positions) > 100:
            person.positions = person.positions[-100:]

    def _remove_track(self, track_id: int):
        """Remove track"""
        if track_id in self.tracked_persons:
            del self.tracked_persons[track_id]
        if track_id in self.disappeared:
            del self.disappeared[track_id]

    def _check_loitering(self, track_id: int, current_time: float) -> Optional[LoiteringAlert]:
        """Check if person is loitering"""
        person = self.tracked_persons[track_id]

        duration = current_time - person.first_seen

        if duration < self.loiter_threshold:
            return None

        # Check movement
        if len(person.positions) < 2:
            return None

        # Calculate total movement
        positions = person.positions[-50:]  # Last 50 positions
        total_movement = 0

        for i in range(1, len(positions)):
            dx = positions[i][0] - positions[i-1][0]
            dy = positions[i][1] - positions[i-1][1]
            total_movement += np.sqrt(dx**2 + dy**2)

        # Average movement per frame
        avg_movement = total_movement / len(positions)

        # Low movement = loitering
        if avg_movement < self.movement_threshold / 10:
            person.is_loitering = True

            return LoiteringAlert(
                track_id=track_id,
                duration=duration,
                location=person.positions[-1],
                bbox=person.bbox,
                timestamp=current_time
            )

        return None

    def get_tracked_persons(self) -> List[TrackedPerson]:
        """Get all tracked persons"""
        return list(self.tracked_persons.values())

    def draw_tracking(
        self,
        frame: np.ndarray,
        show_trails: bool = True
    ) -> np.ndarray:
        """Draw tracking visualization"""
        result = frame.copy()

        for person in self.tracked_persons.values():
            x1, y1, x2, y2 = person.bbox

            # Color based on loitering status
            if person.is_loitering:
                color = (0, 0, 255)  # Red
                label = f"LOITERING #{person.track_id}"
            else:
                color = (0, 255, 0)  # Green
                duration = time.time() - person.first_seen
                label = f"#{person.track_id} ({duration:.0f}s)"

            # Draw bbox
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
            cv2.putText(result, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Draw trail
            if show_trails and len(person.positions) > 1:
                points = np.array(person.positions[-30:], dtype=np.int32)
                cv2.polylines(result, [points], False, color, 2)

        return result

    def reset(self):
        """Reset tracker"""
        self.tracked_persons = {}
        self.next_id = 0
        self.disappeared = {}
        self.alerts = []
