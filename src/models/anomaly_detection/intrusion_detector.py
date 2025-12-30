"""
Intrusion Detection
===================
Detect intrusion into defined zones
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from enum import Enum
import time


class ZoneStatus(Enum):
    """Status of monitored zone"""
    CLEAR = "clear"
    WARNING = "warning"
    ALERT = "alert"


@dataclass
class Zone:
    """Monitored zone definition"""
    name: str
    polygon: np.ndarray  # Points defining zone boundary
    is_restricted: bool = True
    alert_after_seconds: float = 2.0  # Time before triggering alert


@dataclass
class IntrusionEvent:
    """Intrusion detection event"""
    zone_name: str
    timestamp: float
    object_bbox: Tuple[int, int, int, int]
    duration: float
    status: ZoneStatus


class IntrusionDetector:
    """
    Detect intrusion into restricted zones

    Combines object detection with zone monitoring
    """

    def __init__(
        self,
        object_detector=None,
        alert_threshold: float = 2.0
    ):
        """
        Initialize intrusion detector

        Args:
            object_detector: YOLOv8 or other detector (optional)
            alert_threshold: Seconds before alert
        """
        self.object_detector = object_detector
        self.alert_threshold = alert_threshold

        self.zones: Dict[str, Zone] = {}
        self.zone_entries: Dict[str, Dict] = {}  # Track objects in zones
        self.events: List[IntrusionEvent] = []

    def add_zone(
        self,
        name: str,
        points: List[Tuple[int, int]],
        is_restricted: bool = True,
        alert_after: float = 2.0
    ):
        """
        Add a monitoring zone

        Args:
            name: Zone identifier
            points: List of (x, y) points defining polygon
            is_restricted: Whether zone is restricted
            alert_after: Seconds before alert
        """
        polygon = np.array(points, dtype=np.int32)
        self.zones[name] = Zone(
            name=name,
            polygon=polygon,
            is_restricted=is_restricted,
            alert_after_seconds=alert_after
        )
        self.zone_entries[name] = {}

    def remove_zone(self, name: str):
        """Remove a zone"""
        if name in self.zones:
            del self.zones[name]
            del self.zone_entries[name]

    def check_intrusion(
        self,
        frame: np.ndarray,
        detections: Optional[List] = None
    ) -> List[IntrusionEvent]:
        """
        Check for intrusions in all zones

        Args:
            frame: BGR image
            detections: Optional list of detections (bbox tuples)
                       If None, will use object_detector

        Returns:
            List of IntrusionEvent
        """
        current_time = time.time()
        events = []

        # Get detections
        if detections is None and self.object_detector is not None:
            results = self.object_detector(frame, classes=[0], verbose=False)[0]  # Person class
            detections = []
            if results.boxes is not None:
                for box in results.boxes:
                    bbox = tuple(box.xyxy[0].cpu().numpy().astype(int))
                    detections.append(bbox)

        if detections is None:
            detections = []

        # Check each zone
        for zone_name, zone in self.zones.items():
            zone_events = self._check_zone(zone, detections, current_time)
            events.extend(zone_events)

        self.events.extend(events)
        return events

    def _check_zone(
        self,
        zone: Zone,
        detections: List[Tuple],
        current_time: float
    ) -> List[IntrusionEvent]:
        """Check single zone for intrusions"""
        events = []
        current_in_zone = set()

        for i, bbox in enumerate(detections):
            x1, y1, x2, y2 = bbox

            # Check if center point is in zone
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            if self._point_in_polygon((center_x, center_y), zone.polygon):
                object_id = f"obj_{i}"  # Simple tracking
                current_in_zone.add(object_id)

                # Check if already tracking
                if object_id in self.zone_entries[zone.name]:
                    entry_time = self.zone_entries[zone.name][object_id]['entry_time']
                    duration = current_time - entry_time

                    # Determine status
                    if duration >= zone.alert_after_seconds:
                        status = ZoneStatus.ALERT
                    elif duration >= zone.alert_after_seconds / 2:
                        status = ZoneStatus.WARNING
                    else:
                        status = ZoneStatus.CLEAR

                    if status != ZoneStatus.CLEAR:
                        events.append(IntrusionEvent(
                            zone_name=zone.name,
                            timestamp=current_time,
                            object_bbox=bbox,
                            duration=duration,
                            status=status
                        ))
                else:
                    # New entry
                    self.zone_entries[zone.name][object_id] = {
                        'entry_time': current_time,
                        'bbox': bbox
                    }

        # Clean up objects that left the zone
        to_remove = []
        for object_id in self.zone_entries[zone.name]:
            if object_id not in current_in_zone:
                to_remove.append(object_id)

        for object_id in to_remove:
            del self.zone_entries[zone.name][object_id]

        return events

    def _point_in_polygon(self, point: Tuple[int, int], polygon: np.ndarray) -> bool:
        """Check if point is inside polygon"""
        return cv2.pointPolygonTest(polygon, point, False) >= 0

    def get_zone_status(self, zone_name: str) -> ZoneStatus:
        """Get current status of a zone"""
        if zone_name not in self.zones:
            return ZoneStatus.CLEAR

        entries = self.zone_entries.get(zone_name, {})
        if not entries:
            return ZoneStatus.CLEAR

        current_time = time.time()
        zone = self.zones[zone_name]

        max_duration = 0
        for obj_id, data in entries.items():
            duration = current_time - data['entry_time']
            max_duration = max(max_duration, duration)

        if max_duration >= zone.alert_after_seconds:
            return ZoneStatus.ALERT
        elif max_duration >= zone.alert_after_seconds / 2:
            return ZoneStatus.WARNING
        return ZoneStatus.CLEAR

    def draw_zones(
        self,
        frame: np.ndarray,
        show_status: bool = True
    ) -> np.ndarray:
        """Draw zones on frame"""
        result = frame.copy()

        status_colors = {
            ZoneStatus.CLEAR: (0, 255, 0),
            ZoneStatus.WARNING: (0, 255, 255),
            ZoneStatus.ALERT: (0, 0, 255)
        }

        for zone_name, zone in self.zones.items():
            status = self.get_zone_status(zone_name)
            color = status_colors[status]

            # Draw zone boundary
            cv2.polylines(result, [zone.polygon], True, color, 2)

            # Fill with transparency
            overlay = result.copy()
            cv2.fillPoly(overlay, [zone.polygon], color)
            cv2.addWeighted(overlay, 0.2, result, 0.8, 0, result)

            # Draw label
            x, y = zone.polygon[0]
            cv2.putText(
                result, f"{zone_name}: {status.value}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )

        return result

    def clear_events(self):
        """Clear event history"""
        self.events = []
