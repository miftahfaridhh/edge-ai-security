"""
Motion Detection
================
Detect motion and movement in video streams
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class MotionLevel(Enum):
    """Motion intensity level"""
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3


@dataclass
class MotionRegion:
    """Detected motion region"""
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    area: int
    centroid: Tuple[int, int]
    motion_level: MotionLevel


class MotionDetector:
    """
    Motion detection using background subtraction

    Supports multiple algorithms:
    - MOG2: Good for outdoor scenes
    - KNN: Better for indoor/stable backgrounds
    """

    def __init__(
        self,
        algorithm: str = 'MOG2',
        history: int = 500,
        threshold: float = 16.0,
        detect_shadows: bool = True,
        min_area: int = 500,
        learning_rate: float = -1
    ):
        """
        Initialize motion detector

        Args:
            algorithm: 'MOG2' or 'KNN'
            history: Number of frames for background model
            threshold: Threshold for foreground detection
            detect_shadows: Whether to detect shadows
            min_area: Minimum contour area to consider
            learning_rate: Background learning rate (-1 for auto)
        """
        self.algorithm = algorithm
        self.min_area = min_area
        self.learning_rate = learning_rate

        # Create background subtractor
        if algorithm == 'MOG2':
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=history,
                varThreshold=threshold,
                detectShadows=detect_shadows
            )
        else:  # KNN
            self.bg_subtractor = cv2.createBackgroundSubtractorKNN(
                history=history,
                dist2Threshold=threshold,
                detectShadows=detect_shadows
            )

        # Morphological kernels
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))

        self.frame_count = 0
        self.motion_history: List[float] = []

    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, List[MotionRegion]]:
        """
        Detect motion in frame

        Args:
            frame: BGR image from OpenCV

        Returns:
            (foreground_mask, list of MotionRegion)
        """
        self.frame_count += 1

        # Apply background subtraction
        fg_mask = self.bg_subtractor.apply(frame, learningRate=self.learning_rate)

        # Remove shadows (marked as gray 127)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # Noise removal
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernel_open)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel_close)

        # Find contours
        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # Filter and create motion regions
        regions = []
        total_motion_area = 0

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue

            total_motion_area += area

            x, y, w, h = cv2.boundingRect(contour)

            # Calculate centroid
            M = cv2.moments(contour)
            if M['m00'] > 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
            else:
                cx, cy = x + w // 2, y + h // 2

            # Determine motion level based on area
            if area < 2000:
                level = MotionLevel.LOW
            elif area < 10000:
                level = MotionLevel.MEDIUM
            else:
                level = MotionLevel.HIGH

            regions.append(MotionRegion(
                bbox=(x, y, w, h),
                area=area,
                centroid=(cx, cy),
                motion_level=level
            ))

        # Track motion history
        frame_area = frame.shape[0] * frame.shape[1]
        motion_ratio = total_motion_area / frame_area
        self.motion_history.append(motion_ratio)
        if len(self.motion_history) > 100:
            self.motion_history = self.motion_history[-100:]

        return fg_mask, regions

    def get_overall_motion_level(self) -> MotionLevel:
        """Get overall motion level based on recent history"""
        if not self.motion_history:
            return MotionLevel.NONE

        avg_motion = sum(self.motion_history[-30:]) / min(30, len(self.motion_history))

        if avg_motion < 0.01:
            return MotionLevel.NONE
        elif avg_motion < 0.05:
            return MotionLevel.LOW
        elif avg_motion < 0.15:
            return MotionLevel.MEDIUM
        else:
            return MotionLevel.HIGH

    def get_motion_percentage(self) -> float:
        """Get motion percentage from last frame"""
        if self.motion_history:
            return self.motion_history[-1] * 100
        return 0.0

    def reset(self):
        """Reset background model"""
        if self.algorithm == 'MOG2':
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2()
        else:
            self.bg_subtractor = cv2.createBackgroundSubtractorKNN()
        self.motion_history = []
        self.frame_count = 0

    def draw_motion(
        self,
        frame: np.ndarray,
        regions: List[MotionRegion],
        show_bbox: bool = True,
        show_centroid: bool = True
    ) -> np.ndarray:
        """Draw motion regions on frame"""
        result = frame.copy()

        colors = {
            MotionLevel.LOW: (0, 255, 0),
            MotionLevel.MEDIUM: (0, 255, 255),
            MotionLevel.HIGH: (0, 0, 255)
        }

        for region in regions:
            color = colors.get(region.motion_level, (255, 255, 255))

            if show_bbox:
                x, y, w, h = region.bbox
                cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)

            if show_centroid:
                cx, cy = region.centroid
                cv2.circle(result, (cx, cy), 5, color, -1)

        return result
