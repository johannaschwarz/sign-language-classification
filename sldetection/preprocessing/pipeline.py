from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from sldetection.preprocessing.landmark_extractor import (
    LandmarkExtractor,
    PoseExtractor,
)
from sldetection.preprocessing.utils import extract_frames_from_video

POSE_EXTRACTOR_MODEL = Path("./models/mediapipe/pose_landmarker_heavy.task")


def extract_landmarks_from_video(
    extractor: LandmarkExtractor, video_path: Path, output_path: Path
) -> None:
    """
    Extract landmarks from the given video and save them to the output file.

    :param extractor: The landmark extractor to use.
    :param video_path: The path to the video.
    :param output_path: The path to the output file.

    :author: Niklas Rousset
    """

    frames, fps = extract_frames_from_video(video_path)
    landmarks = extractor.extract_landmarks_from_video(frames, fps)
    np.save(output_path, landmarks)


def extract_landmarks_from_videos(
    extractor: LandmarkExtractor,
    videos_path: Path,
    output_path: Path,
    ignore_existing: bool = False,
) -> None:
    """
    Extract landmarks from all videos in the given directory and save them to the output directory in one file per video.
    The extraction is done concurrently using a ThreadPoolExecutor.

    :param extractor: The landmark extractor to use.
    :param videos_path: The path to the directory containing the videos.
    :param output_path: The path to the directory where the extracted landmarks should be saved.
    :param ignore_existing: If True, existing output files will be ignored and not re-computed.

    :author: Niklas Rousset
    """
    output_path.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = []
        for video_path in list(videos_path.iterdir()):
            video_data_output_path = output_path / f"{video_path.stem}.npy"
            if ignore_existing and video_data_output_path.exists():
                continue

            futures.append(
                executor.submit(
                    extract_landmarks_from_video,
                    extractor,
                    video_path,
                    video_data_output_path,
                )
            )
        for future in futures:
            future.result()


if __name__ == "__main__":
    extractor = PoseExtractor(str(POSE_EXTRACTOR_MODEL))

    extract_landmarks_from_videos(
        extractor=extractor,
        videos_path=Path(
            "/Users/niklasrousset/University/Master/wise24/iml/WLASL/start_kit/videos"
        ),
        output_path=Path("./data/preprocessed/wlasl/pose"),
        ignore_existing=True,
    )
