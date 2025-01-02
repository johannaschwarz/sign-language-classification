import json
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


def get_videos_from_label_data(label_data_path: Path) -> list[str]:
    """
    Get the file names of videos that are part of the dataset described in the given label data file. (WLASL format)
    :returns: list of file names of the videos

    :author: Niklas Rousset
    """

    data = json.loads(label_data_path.read_text())
    videos = []
    for gloss in data:
        for instance in gloss["instances"]:
            videos.append(f"{instance['video_id']}.mp4")

    return videos
