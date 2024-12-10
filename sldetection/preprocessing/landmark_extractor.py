from abc import ABC, abstractmethod

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import RunningMode
from mediapipe.tasks.python.vision.pose_landmarker import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    PoseLandmarkerResult,
)

from sldetection.preprocessing.mediapipe_helpers import draw_pose_landmarks_on_image


class LandmarkExtractor(ABC):
    """
    Abstract class for extracting landmarks from a video

    :authors: Johanna Schwarz, Niklas Rousset
    """

    @abstractmethod
    def _create_landmarker(self):
        """
        :returns: The mediapipe landmark detector
        """

    @abstractmethod
    def mediapipe_to_features(self, landmark_results: list) -> np.ndarray:
        """
        Converts mediapipe landmarks to features

        :param landmarks: list of mediapipe landmark results
        :returns: np.ndarray of features
        """

    def _extract_landmarks(self, frames: list[np.ndarray], fps: int) -> list:
        """
        Extracts landmarks from a list of frames

        :param frames: list of cv2 frames
        :param fps: frames per second of the video
        :returns: list of mediapipe landmark results
        """
        landmarker = self._create_landmarker()

        frame_timestamp_ms = 0
        landmark_results = []

        for frame in frames:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            landmarker_result = landmarker.detect_for_video(
                mp_image, int(frame_timestamp_ms)
            )

            landmark_results.append(landmarker_result)

            frame_timestamp_ms += 1000 / fps

        return landmark_results

    def extract_landmarks_from_video(
        self, frames: list[np.ndarray], fps: float
    ) -> np.ndarray:
        """
        Extracts landmarks from a list of frames of a video

        :param frames: list of cv2 frames
        :param fps: frames per second of the video
        :returns: vector of features per frame
        """
        return self.mediapipe_to_features(self._extract_landmarks(frames, fps))

    def create_output_video_with_landmarks(
        self, input_frames: list[np.ndarray], fps: float, output_path: str
    ):
        """
        Draws landmarks on the given frames and writes the output to a video file.

        :param input_frames: list of original frames (np.ndarray)
        :param fps: frames per second of the output video
        :param output_path: path to the output video file
        """
        landmark_results = self._extract_landmarks(input_frames, fps)

        # Assume all frames are same size and shape is (height, width, channels)
        height, width, _ = input_frames[0].shape

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        for frame, result in zip(input_frames, landmark_results):
            if result and result.pose_landmarks:
                frame = draw_pose_landmarks_on_image(frame, result)

            out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        out.release()


class PoseExtractor(LandmarkExtractor):
    """
    Extracts pose landmarks from a video

    :authors: Johanna Schwarz, Niklas Rousset
    """

    def __init__(self, model_path: str):
        """
        :param model_path: path to the mediapipe pose landmark model
        """
        self.model_path = model_path

    def _create_landmarker(self):
        """
        :returns: The mediapipe pose landmark detector
        """
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_path),
            running_mode=RunningMode.VIDEO,
        )
        return PoseLandmarker.create_from_options(options)

    def mediapipe_to_features(
        self, landmark_results: list[PoseLandmarkerResult]
    ) -> np.ndarray:
        """
        Converts mediapipe pose landmarks to features.
        Only the World Landmarks are used for the output.

        :param landmarks: list of mediapipe landmark results
        :returns: np.ndarray of features
        """
        return np.array(
            [
                list(
                    map(
                        lambda world_landmark: (
                            world_landmark.x,
                            world_landmark.y,
                            world_landmark.z,
                        ),
                        # we only have one pose per frame
                        landmark_result.pose_world_landmarks[0],
                    )
                )
                for landmark_result in landmark_results
                if landmark_result.pose_world_landmarks
            ]
        )
