import argparse
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from sldetection.preprocessing.dataset import SignLanguageDataset
from sldetection.preprocessing.landmark_extractor import (
    FaceLandmarkExtractor,
    HandLandmarkExtractor,
    HolisticLandmarkExtractor,
    PoseExtractor,
)
from sldetection.preprocessing.pipeline import (
    DEFAULT_FPS,
    FACE_LANDMARK_EXTRACTOR_MODEL,
    HAND_LANDMARK_EXTRACTOR_MODEL,
    POSE_EXTRACTOR_MODEL,
)
from sldetection.preprocessing.utils import (
    extract_frames_from_image_folder,
    extract_frames_from_video,
)


def main():
    """
    Draw landmarks on videos in the given directory with the given landmark extractor.

    :author: Johanna Schwarz
    """
    logging.basicConfig(level=logging.INFO)
    load_dotenv()
    DATA_PATH = os.getenv("VIDEO_DATA_DIR")
    OUTPUT_PATH = os.getenv("EXTRACTION_OUTPUT_DIR")
    if OUTPUT_PATH:
        OUTPUT_PATH = os.path.join(OUTPUT_PATH, "annotated")

    if OUTPUT_PATH is None:
        raise ValueError("Please set the environment variable EXTRACTION_OUTPUT_DIR")
    if DATA_PATH is None:
        raise ValueError("Please set the environment variable VIDEO_DATA_DIR")

    available_extractors = {
        "pose": PoseExtractor(str(POSE_EXTRACTOR_MODEL)),
        "hand": HandLandmarkExtractor(str(HAND_LANDMARK_EXTRACTOR_MODEL)),
        "face": FaceLandmarkExtractor(str(FACE_LANDMARK_EXTRACTOR_MODEL)),
        "holistic": HolisticLandmarkExtractor(),
    }

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-e",
        "--extractors",
        nargs="+",
        help="Specify the type of landmarks to extract (Available: all, pose, hand)",
        choices=list(available_extractors.keys()) + ["all"],
        default=["face"],
    )
    parser.add_argument(
        "-f",
        "--file",
        required=True,
        help="Specify the video file to process",
    )
    args = parser.parse_args()

    extractors = {}
    for passed_extractor in args.extractors:
        if passed_extractor == "all":
            extractors = available_extractors
            break

        extractors[passed_extractor] = available_extractors[passed_extractor]

    file_path = os.path.join(DATA_PATH, args.file)
    if not os.path.exists(file_path):
        logging.error(f"Path {file_path} does not exist")
        return

    Path(OUTPUT_PATH).mkdir(parents=True, exist_ok=True)

    logging.info(f"Selected extractors: {', '.join(extractors.keys())}")
    logging.info(f"Drawing landmarks on {args.file}")
    video_filename = os.path.splitext(os.path.basename(file_path))[0]

    for extractor_name, extractor in extractors.items():
        frames = []
        fps = DEFAULT_FPS

        if Path(file_path).suffix == ".mp4":
            frames, fps = extract_frames_from_video(Path(file_path))
        elif Path(file_path).is_dir():
            frames = extract_frames_from_image_folder(Path(file_path))

        output_path = os.path.join(
            OUTPUT_PATH, f"{video_filename}_{extractor_name}.mp4"
        )

        keep_landmarks = None
        if extractor_name == "pose":
            keep_landmarks = SignLanguageDataset.KEEP_POSE_LANDMARKS
        elif extractor_name == "face":
            keep_landmarks = SignLanguageDataset.KEEP_FACE_LANDMARKS

        extractor.create_output_video_with_landmarks(
            frames,
            fps,
            output_path,
            keep_landmarks=keep_landmarks,
        )
        logging.info(f"Landmarks drawn by {extractor_name} saved to {output_path}")


if __name__ == "__main__":
    main()
