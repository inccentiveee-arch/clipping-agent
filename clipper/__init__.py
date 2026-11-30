"""Autonomous multi-page clipping team."""

import os

# Quiet OpenCV's DNN backend chatter; must be set before cv2 is imported.
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

__version__ = "0.1.0"
