import argparse
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from sldetection.preprocessing.landmark_extractor import (
    HandLandmarkExtractor,
    PoseExtractor,
)
from sldetection.preprocessing.utils import extract_frames_from_video

POSE_EXTRACTOR_MODEL = Path("./models/mediapipe/pose_landmarker_heavy.task")
HAND_LANDMARK_EXTRACTOR_MODEL = Path("./models/mediapipe/hand_landmarker.task")


def main():
    """
    Draw landmarks on videos in the given directory with the given landmark extractor.

    :author: Johanna Schwarz
    """
    logging.basicConfig(level=logging.INFO)
    load_dotenv()

    available_extractors = {
        "pose": PoseExtractor(str(POSE_EXTRACTOR_MODEL)),
        "hand": HandLandmarkExtractor(str(HAND_LANDMARK_EXTRACTOR_MODEL)),
    }

    parser = argparse.ArgumentParser(description="Draw landmarks on a video file.")
    parser.add_argument(
        "-e",
        "--extractors",
        nargs="+",
        required=True,
        help="Specify the type of landmarks to extract (Available: all, pose, hand)",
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

        if passed_extractor not in available_extractors:
            logging.error(
                f"Unknown landmark extractor: {passed_extractor} (Available: all, {' '.join(available_extractors.keys())})"
            )
            return

        extractors[passed_extractor] = available_extractors[passed_extractor]

    DATA_PATH = os.getenv("VIDEO_DATA_DIR")
    OUTPUT_PATH = os.getenv("EXTRACTION_OUTPUT_DIR")
    if OUTPUT_PATH:
        OUTPUT_PATH = os.path.join(OUTPUT_PATH, "annotated")

    if OUTPUT_PATH is None:
        raise ValueError("Please set the environment variable EXTRACTION_OUTPUT_DIR")
    if DATA_PATH is None:
        raise ValueError("Please set the environment variable VIDEO_DATA_DIR")

    file_path = os.path.join(DATA_PATH, args.file)
    if not os.path.isfile(file_path):
        logging.error(f"Video file {file_path} does not exist")
        return

    Path(OUTPUT_PATH).mkdir(parents=True, exist_ok=True)

    logging.info(f"Selected extractors: {', '.join(extractors.keys())}")
    logging.info(f"Drawing landmarks on {args.file}")
    video_filename = os.path.splitext(os.path.basename(file_path))[0]

    for extractor_name, extractor in extractors.items():
        frames, fps = extract_frames_from_video(Path(file_path))
        output_path = os.path.join(
            OUTPUT_PATH, f"{video_filename}_{extractor_name}.mp4"
        )
        if os.path.exists(output_path):
            logging.info(f"Output file {output_path} already exists, skipping")
            continue

        extractor.create_output_video_with_landmarks(
            frames,
            fps,
            output_path,
        )
        logging.info(f"Landmarks drawn by {extractor_name} saved to {output_path}")


if __name__ == "__main__":
    main()
