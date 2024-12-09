from pathlib import Path

import cv2
import numpy as np


def extract_frames_from_video(video_path: Path) -> tuple[list[np.ndarray], float]:
    """
    Extracts frames from a video

    :param video_path: path to the video
    :returns: list of frames and the fps of the video
    :author: Niklas Rousset
    """
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return frames, fps
