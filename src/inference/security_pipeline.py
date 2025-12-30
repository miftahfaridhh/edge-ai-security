"""
Security Pipeline
=================
Complete security monitoring pipeline
"""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import time

from ..models.anomaly_detection.motion_detector import MotionDetector, MotionLevel
from ..models.anomaly_detection.intrusion_detector import IntrusionDetector, IntrusionEvent
from ..models.anomaly_detection.loitering_detector import LoiteringDetector, LoiteringAlert


@dataclass
class SecurityAlert:
    """Security alert"""
    alert_type: str  # 'motion', 'intrusion', 'loitering'
    severity: str    # 'low', 'medium', 'high'
    message: str
    location: Optional[Tuple[int, int]]
    timestamp: float


class SecurityPipeline:
    """
    Complete security monitoring pipeline

    Combines motion, intrusion, and loitering detection
    """

    def __init__(
        self,
        object_detector=None,
        enable_motion: bool = True,
        enable_intrusion: bool = True,
        enable_loitering: bool = True,
        loiter_threshold: float = 30.0
    ):
        """
        Initialize security pipeline

        Args:
            object_detector: Optional YOLOv8 detector
            enable_motion: Enable motion detection
            enable_intrusion: Enable intrusion detection
            enable_loitering: Enable loitering detection
            loiter_threshold: Seconds before loitering alert
        """
        self.object_detector = object_detector
        self.enable_motion = enable_motion
        self.enable_intrusion = enable_intrusion
        self.enable_loitering = enable_loitering

        # Initialize detectors
        if enable_motion:
            self.motion_detector = MotionDetector()

        if enable_intrusion:
            self.intrusion_detector = IntrusionDetector(object_detector)

        if enable_loitering:
            self.loitering_detector = LoiteringDetector(
                loiter_threshold=loiter_threshold
            )

        self.alerts: List[SecurityAlert] = []
        self.frame_count = 0

    def add_restricted_zone(
        self,
        name: str,
        points: List[Tuple[int, int]],
        alert_after: float = 2.0
    ):
        """Add restricted zone for intrusion detection"""
        if self.enable_intrusion:
            self.intrusion_detector.add_zone(
                name, points, is_restricted=True, alert_after=alert_after
            )

    def process(self, frame: np.ndarray) -> Dict:
        """
        Process frame through security pipeline

        Args:
            frame: BGR image

        Returns:
            Dict with all detection results
        """
        self.frame_count += 1
        current_time = time.time()
        results = {
            'frame': frame.copy(),
            'motion': None,
            'intrusion': [],
            'loitering': [],
            'alerts': [],
            'detections': []
        }

        # Object detection
        person_bboxes = []
        if self.object_detector is not None:
            det_results = self.object_detector(frame, classes=[0], verbose=False)[0]
            if det_results.boxes is not None:
                for box in det_results.boxes:
                    bbox = tuple(box.xyxy[0].cpu().numpy().astype(int))
                    person_bboxes.append(bbox)
        results['detections'] = person_bboxes

        # Motion detection
        if self.enable_motion:
            fg_mask, motion_regions = self.motion_detector.detect(frame)
            motion_level = self.motion_detector.get_overall_motion_level()

            results['motion'] = {
                'mask': fg_mask,
                'regions': motion_regions,
                'level': motion_level,
                'percentage': self.motion_detector.get_motion_percentage()
            }

            # Generate alert for high motion
            if motion_level == MotionLevel.HIGH:
                self.alerts.append(SecurityAlert(
                    alert_type='motion',
                    severity='high',
                    message='High motion detected',
                    location=None,
                    timestamp=current_time
                ))

        # Intrusion detection
        if self.enable_intrusion:
            intrusion_events = self.intrusion_detector.check_intrusion(
                frame, person_bboxes
            )
            results['intrusion'] = intrusion_events

            for event in intrusion_events:
                severity = 'high' if event.status.value == 'alert' else 'medium'
                self.alerts.append(SecurityAlert(
                    alert_type='intrusion',
                    severity=severity,
                    message=f'Intrusion in {event.zone_name}',
                    location=((event.object_bbox[0]+event.object_bbox[2])//2,
                              (event.object_bbox[1]+event.object_bbox[3])//2),
                    timestamp=current_time
                ))

        # Loitering detection
        if self.enable_loitering:
            loiter_alerts = self.loitering_detector.update(person_bboxes)
            results['loitering'] = loiter_alerts

            for alert in loiter_alerts:
                self.alerts.append(SecurityAlert(
                    alert_type='loitering',
                    severity='medium',
                    message=f'Loitering detected ({alert.duration:.0f}s)',
                    location=alert.location,
                    timestamp=current_time
                ))

        results['alerts'] = self.alerts[-10:]  # Keep last 10 alerts
        return results

    def draw_all(self, frame: np.ndarray, results: Dict) -> np.ndarray:
        """Draw all detection results on frame"""
        output = frame.copy()

        # Draw motion
        if results['motion'] and results['motion']['regions']:
            output = self.motion_detector.draw_motion(
                output, results['motion']['regions']
            )

        # Draw zones
        if self.enable_intrusion:
            output = self.intrusion_detector.draw_zones(output)

        # Draw tracking
        if self.enable_loitering:
            output = self.loitering_detector.draw_tracking(output)

        # Draw alert panel
        output = self._draw_alert_panel(output, results)

        return output

    def _draw_alert_panel(self, frame: np.ndarray, results: Dict) -> np.ndarray:
        """Draw alert status panel"""
        h, w = frame.shape[:2]

        # Background panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (280, 140), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title
        cv2.putText(frame, "SECURITY MONITOR", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Motion status
        if results['motion']:
            level = results['motion']['level']
            level_colors = {
                MotionLevel.NONE: (128, 128, 128),
                MotionLevel.LOW: (0, 255, 0),
                MotionLevel.MEDIUM: (0, 255, 255),
                MotionLevel.HIGH: (0, 0, 255)
            }
            color = level_colors.get(level, (255, 255, 255))
            cv2.putText(frame, f"Motion: {level.name}", (20, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Person count
        cv2.putText(frame, f"Persons: {len(results['detections'])}", (20, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Active alerts
        active_alerts = len([a for a in results['alerts']
                           if time.time() - a.timestamp < 5])
        alert_color = (0, 0, 255) if active_alerts > 0 else (0, 255, 0)
        cv2.putText(frame, f"Alerts: {active_alerts}", (20, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, alert_color, 1)

        # Latest alert message
        if results['alerts']:
            latest = results['alerts'][-1]
            cv2.putText(frame, f"Last: {latest.message[:25]}", (20, 130),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        return frame

    def reset(self):
        """Reset all detectors"""
        if self.enable_motion:
            self.motion_detector.reset()
        if self.enable_intrusion:
            self.intrusion_detector.clear_events()
        if self.enable_loitering:
            self.loitering_detector.reset()
        self.alerts = []
        self.frame_count = 0
