import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from sldetection.preprocessing.landmark_extractor import (
    FaceLandmarkExtractor,
    HandLandmarkExtractor,
    HolisticLandmarkExtractor,
    LandmarkExtractor,
    PoseExtractor,
)
from sldetection.preprocessing.utils import (
    extract_frames_from_image_folder,
    extract_frames_from_video,
    get_videos_from_label_data,
)

POSE_EXTRACTOR_MODEL = Path("../models/mediapipe/pose_landmarker_heavy.task")
HAND_LANDMARK_EXTRACTOR_MODEL = Path("../models/mediapipe/hand_landmarker.task")
FACE_LANDMARK_EXTRACTOR_MODEL = Path("../models/mediapipe/face_landmarker.task")

DEFAULT_FPS = 60


def extract_landmarks_from_video(
    extractor: LandmarkExtractor, video_path: Path
) -> np.ndarray:
    """
    Extract landmarks from the given video.

    :param extractor: The landmark extractor to use.
    :param video_path: The path to the video.
    :returns: The extracted landmarks.

    :authors: Johanna Schwarz, Niklas Rousset
    """
    fps = DEFAULT_FPS
    frames = []

    if video_path.with_suffix(".mp4").exists():
        # WLASL dataset videos are in mp4 format
        frames, fps = extract_frames_from_video(video_path.with_suffix(".mp4"))
    elif video_path.is_dir():
        # AVASAG dataset videos are in image folders
        frames = extract_frames_from_image_folder(video_path)
    else:
        raise FileNotFoundError(f"Video file not found: {video_path}")

    return extractor.extract_landmarks_from_video(frames, fps)


def extract_landmarks_from_video_to_file(
    extractor: LandmarkExtractor, video_path: Path, output_path: Path
) -> None:
    """
    Extract landmarks from the given video and save them to the output file.

    :param extractor: The landmark extractor to use.
    :param video_path: The path to the video.
    :param output_path: The path to the output file.

    :author: Niklas Rousset
    """
    try:
        landmarks = extract_landmarks_from_video(extractor, video_path)
        np.save(output_path, landmarks)
    except Exception as e:
        logging.error(
            f"An extraction error occurred: {e} - Ignoring {video_path.name} and continuing"
        )


def extract_landmarks_from_videos(
    extractor: LandmarkExtractor,
    videos_path: Path,
    output_path: Path,
    ignore_existing: bool = False,
    video_filenames: list[str] | None = None,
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

    if video_filenames is None:
        video_filenames = list(videos_path.iterdir())
    else:
        video_filenames = [videos_path / filename for filename in video_filenames]

    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = []
        for video_path in video_filenames:
            video_data_output_path = output_path / f"{video_path.stem}.npy"
            if ignore_existing and video_data_output_path.exists():
                continue

            futures.append(
                executor.submit(
                    extract_landmarks_from_video_to_file,
                    extractor,
                    video_path,
                    video_data_output_path,
                )
            )
        for future in futures:
            future.result()


def main():
    """
    Main function to extract landmarks from videos using the extractors specified via cli arguments.

    :author: Niklas Rousset
    """
    available_extractors = {
        "pose": PoseExtractor(str(POSE_EXTRACTOR_MODEL)),
        "hand": HandLandmarkExtractor(str(HAND_LANDMARK_EXTRACTOR_MODEL)),
        "face": FaceLandmarkExtractor(str(FACE_LANDMARK_EXTRACTOR_MODEL)),
        "holistic": HolisticLandmarkExtractor(extract=["hand"]),
    }

    if len(sys.argv) < 2:
        logging.error(
            f"Please specify the type of landmarks to extract (Available: all, {', '.join(available_extractors.keys())})"
        )
        return

    extractors = {}
    for passed_extractor in sys.argv[1:]:
        if passed_extractor == "all":
            extractors = available_extractors
            break

        if passed_extractor not in available_extractors:
            logging.error(
                f"Unknown landmark extractor: {passed_extractor} (Available: all, {', '.join(available_extractors.keys())})"
            )
            return

        extractors[passed_extractor] = available_extractors[passed_extractor]

    logging.info(f"Selected extractors: {', '.join(extractors.keys())}")
    logging.info(f"Extracting landmarks from videos in {DATA_PATH}")
    logging.info(f"Video files are filtered by available label data in {LABEL_DATA}")
    logging.info(f"Output will be saved to {OUTPUT_PATH}")

    videos_to_extract = get_videos_from_label_data(LABEL_DATA)

    for extractor_name, extractor in extractors.items():
        logging.info(
            f"Extracting {extractor_name} landmarks from videos in {DATA_PATH}"
        )
        extract_landmarks_from_videos(
            extractor=extractor,
            videos_path=DATA_PATH,
            output_path=OUTPUT_PATH / extractor_name,
            ignore_existing=True,
            video_filenames=videos_to_extract,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    load_dotenv()

    if "VIDEO_DATA_DIR" not in os.environ:
        raise ValueError("Please set the environment variable VIDEO_DATA_DIR")
    DATA_PATH = Path(os.getenv("VIDEO_DATA_DIR"))

    if "LABEL_DATA" not in os.environ:
        raise ValueError("Please set the environment variable LABEL_DATA")
    LABEL_DATA = Path(os.getenv("LABEL_DATA"))

    if "EXTRACTION_OUTPUT_DIR" not in os.environ:
        raise ValueError("Please set the environment variable EXTRACTION_OUTPUT_DIR")
    OUTPUT_PATH = Path(os.getenv("EXTRACTION_OUTPUT_DIR"))

    main()
