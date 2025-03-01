import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from dotenv import load_dotenv

from sldetection.model.encoder import Encoder
from sldetection.model.utils import select_device
from sldetection.preprocessing.dataset import SignLanguageDataset
from sldetection.preprocessing.landmark_extractor import (
    FaceLandmarkExtractor,
    HandLandmarkExtractor,
    PoseExtractor,
)
from sldetection.preprocessing.pipeline import (
    FACE_LANDMARK_EXTRACTOR_MODEL,
    HAND_LANDMARK_EXTRACTOR_MODEL,
    POSE_EXTRACTOR_MODEL,
    extract_landmarks_from_video,
)
from sldetection.preprocessing.utils import extract_frames_from_video


class Inferrer:
    """
    Class for performing inference on a video file.

    :authors: Johanna Schwarz, Niklas Rousset
    """

    def __init__(self, model_spec_path: Path):
        """
        Initializes the Inferrer.

        :param model_spec_path: Path to the model specification file that contains the model parameters and information about the data.
        """
        with model_spec_path.open("r") as f:
            model_params = json.load(f)

        # Initialize model class according to the model spec file
        self.model = Encoder(
            model_params["num_features"],
            model_params["num_classes"],
            num_heads=model_params["num_heads"],
        )

        #  Initialize the landmark extractors according to the model spec file
        self.extractors = {}
        for landmark_type in model_params["feature_spec"]:
            if landmark_type == "pose":
                self.extractors["pose"] = PoseExtractor(POSE_EXTRACTOR_MODEL)
            elif landmark_type == "hand":
                self.extractors["hand"] = HandLandmarkExtractor(
                    HAND_LANDMARK_EXTRACTOR_MODEL
                )
            elif landmark_type == "face":
                self.extractors["face"] = FaceLandmarkExtractor(
                    FACE_LANDMARK_EXTRACTOR_MODEL
                )
            else:
                raise ValueError(f"Landmark type {landmark_type} not supported")

        self.device = select_device()
        self.model.load_state_dict(
            torch.load(
                Path("..", model_params["model_path"]),
                weights_only=True,
                map_location=self.device,
            )
        )
        self.model.to(self.device)
        self.model.eval()

        self.classes = model_params["classes"]

    def inference_on_video(self, video_path: Path) -> list[tuple[str, float]]:
        """
        Perform inference on a given video file.

        :param video_path: Path to the video file.
        :return: The top five predictions and their respective probabilities.
        """
        extraction_start_time = time.time()
        with ThreadPoolExecutor() as executor:
            landmarks = list(
                executor.map(
                    lambda extractor: extract_landmarks_from_video(
                        extractor, video_path
                    ),
                    self.extractors.values(),
                )
            )
        extraction_end_time = time.time()

        features = (
            SignLanguageDataset.landmarks_to_features(
                landmarks, feature_types=list(self.extractors.keys())
            )
            .unsqueeze(0)
            .to(self.device)
        )

        classification_start_time = time.time()
        with torch.no_grad():
            output = self.model(
                features,
                torch.tensor([False] * features.shape[1]).unsqueeze(0).to(self.device),
            )
        classification_end_time = time.time()

        logging.info(
            f"Landmark extraction took {extraction_end_time - extraction_start_time:.2f} seconds\n"
            f"Classification took {classification_end_time - classification_start_time:.2f} seconds\n"
            f"Full-inference took: {classification_end_time - extraction_start_time:.2f} seconds"
        )

        probabilities = torch.softmax(output, dim=1).squeeze(0).cpu().numpy()
        top_5_indices = probabilities.argsort()[-5:][::-1]
        top_5_predictions = [
            (self.classes[i], round(float(probabilities[i]), 3)) for i in top_5_indices
        ]

        return top_5_predictions

    def draw_landmarks_on_video(self, video_path: Path) -> Path:
        """
        Draw landmarks on a given video file.

        :param video_path: Path to the video file.
        :return: Path to the video file with landmarks drawn on.
        """
        for landmark_type, extractor in self.extractors.items():

            frames, fps = extract_frames_from_video(Path(video_path))

            extractor.create_output_video_with_landmarks(
                frames,
                fps,
                video_path,
                codec="H264",
                keep_landmarks=SignLanguageDataset.KEEP_LANDMARKS.get(landmark_type),
            )

        return video_path


def main():
    """
    Main function for inference on a given video.

    :authors: Johanna Schwarz, Niklas Rousset
    """
    if len(sys.argv) < 2:
        logging.error(
            "Please specify the video file to process."
            f"It should be located in {DATA_PATH}, as specified by the environment variable VIDEO_DATA_DIR"
        )
        return

    video_path = DATA_PATH / sys.argv[1]
    logging.info(f"Starting inference on video {video_path}...")

    model_spec_path = Path("..", "models", "asl_inference_model.json")

    inferrer = Inferrer(model_spec_path)
    prediction, confidence = inferrer.inference_on_video(video_path)

    logging.info(
        f" Prediction: {prediction}, Confidence: {round(confidence * 100, 2)}%"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    load_dotenv()
    if "VIDEO_DATA_DIR" not in os.environ:
        raise ValueError("Please set the environment variable VIDEO_DATA_DIR")
    DATA_PATH = Path(os.getenv("VIDEO_DATA_DIR"))

    main()
