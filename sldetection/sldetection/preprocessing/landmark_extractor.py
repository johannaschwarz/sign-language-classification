from abc import ABC, abstractmethod
import logging

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark
from mediapipe.tasks.python.vision import RunningMode
from mediapipe.tasks.python.vision.face_landmarker import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    FaceLandmarkerResult,
)
from mediapipe.tasks.python.vision.hand_landmarker import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarkerResult,
)
from mediapipe.tasks.python.vision.holistic_landmarker import HolisticLandmarkerResult
from mediapipe.tasks.python.vision.pose_landmarker import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    PoseLandmarkerResult,
)

from sldetection.preprocessing.mediapipe_helpers import (
    draw_face_landmarks_on_image,
    draw_hand_landmarks_on_image,
    draw_holistic_landmarks_on_image,
    draw_pose_landmarks_on_image,
)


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
    def _draw_landmarks_on_image(self, frame: np.ndarray, result):
        """
        Draws landmarks on an image

        :param frame: cv2 frame
        :param result: mediapipe landmark result
        :returns: cv2 frame with landmarks
        """
        draw_pose_landmarks_on_image(frame, result)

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
        self,
        input_frames: list[np.ndarray],
        fps: float,
        output_path: str,
        codec="avc1",
        keep_landmarks=None,
    ):
        """
        Draws landmarks on the given frames and writes the output to a video file.

        :param input_frames: list of original frames (np.ndarray)
        :param fps: frames per second of the output video
        :param output_path: path to the output video file
        :param codec: codec to use for the output video
        :param keep_landmarks: list of landmark results to keep. Only supported for PoseLandmarkerResults and FaceLandmarkerResults.
        """
        landmark_results = self._extract_landmarks(input_frames, fps)
        if keep_landmarks:
            for result in landmark_results:
                if isinstance(result, PoseLandmarkerResult):
                    if result.pose_landmarks:
                        for i, landmark in enumerate(result.pose_landmarks[0]):
                            if i not in keep_landmarks:
                                landmark.presence = 0.0

                    if result.pose_world_landmarks:
                        for i, landmark in enumerate(result.pose_world_landmarks[0]):
                            if i not in keep_landmarks:
                                landmark.presence = 0.0
                elif isinstance(result, FaceLandmarkerResult):
                    if result.face_landmarks:
                        for i, landmark in enumerate(result.face_landmarks[0]):
                            if i in keep_landmarks:
                                landmark.presence = 0.6
                else:
                    raise ValueError(
                        "The keep_landmarks parameter is only supported for PoseLandmarkerResults and FaceLandmarkerResults"
                    )
        else:
            for result in landmark_results:
                if isinstance(result, FaceLandmarkerResult):
                    for landmark in result.face_landmarks[0]:
                        landmark.presence = 0.6

        # Assume all frames are same size and shape is (height, width, channels)
        height, width, _ = input_frames[0].shape

        fourcc = cv2.VideoWriter_fourcc(*codec)
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        if not out.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*"vp09")
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            if not out.isOpened():
                raise ValueError("Could not open video writer")
            else:
                logging.warning(
                    f"Could not open video writer with codec {codec}. Using 'vp09' instead. Performance may be affected."
                )

        for frame, result in zip(input_frames, landmark_results):
            if result:
                frame = self._draw_landmarks_on_image(frame, result)

            out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        out.release()


class PoseExtractor(LandmarkExtractor):
    """
    Extracts pose landmarks from a video

    :authors: Johanna Schwarz, Niklas Rousset
    """

    _NUMBER_OF_LANDMARKS = 33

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
        Only the Image Normalized Landmarks are used for the output.

        :param landmarks: list of mediapipe landmark results
        :returns: np.ndarray of features
        """
        temporal_features = []
        for landmark_result in landmark_results:
            features = np.zeros((self._NUMBER_OF_LANDMARKS, 3)) - 1

            if not landmark_result.pose_landmarks:
                temporal_features.append(features)
                continue

            features = np.array(
                list(
                    map(
                        lambda landmark: (
                            (
                                landmark.x,
                                landmark.y,
                                landmark.z,
                            )
                        ),
                        # we only have one pose per frame
                        landmark_result.pose_landmarks[0],
                    )
                )
            )
            temporal_features.append(features)

        return np.array(temporal_features)

    def _draw_landmarks_on_image(self, frame: np.ndarray, result: PoseLandmarkerResult):
        """
        Draws pose landmarks on an image

        :param frame: cv2 frame
        :param result: mediapipe landmark result
        :returns: cv2 frame with landmarks
        """
        return draw_pose_landmarks_on_image(frame, result)


class HandLandmarkExtractor(LandmarkExtractor):
    """
    Extracts hand landmarks from a video

    :author: Johanna Schwarz
    """

    _NUMBER_OF_LANDMARKS = 21

    def __init__(self, model_path: str):
        """
        :param model_path: path to the mediapipe hand landmark model
        """
        self.model_path = model_path

    def _create_landmarker(self):
        """
        :returns: The mediapipe hand landmark detector
        """
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_path),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
        )
        return HandLandmarker.create_from_options(options)

    def mediapipe_to_features(
        self, landmark_results: list[HandLandmarkerResult]
    ) -> np.ndarray:
        """
        Converts mediapipe hand landmarks to features.
        The Normalized Landmarks and the handedness are used for the output.

        :param landmarks: list of mediapipe landmark results
        :returns: np.ndarray of features
        """

        temporal_features = []
        for landmark_result in landmark_results:
            features = np.zeros((2, self._NUMBER_OF_LANDMARKS, 3)) - 1

            if not landmark_result.hand_landmarks or not landmark_result.handedness:
                temporal_features.append(features)
                continue

            for landmarks, handedness in zip(
                landmark_result.hand_landmarks, landmark_result.handedness
            ):
                features[handedness[0].index] = np.array(
                    list(
                        map(
                            lambda landmark: (
                                (
                                    landmark.x,
                                    landmark.y,
                                    landmark.z,
                                )
                            ),
                            landmarks,
                        )
                    )
                )

            temporal_features.append(features)

        temporal_features = np.array(temporal_features)

        return temporal_features.reshape(
            (
                temporal_features.shape[0],
                temporal_features.shape[1] * temporal_features.shape[2],
                temporal_features.shape[3],
            )
        )

    def _draw_landmarks_on_image(self, frame: np.ndarray, result: HandLandmarkerResult):
        """
        Draws hand landmarks on an image

        :param frame: cv2 frame
        :param result: mediapipe landmark result
        :returns: cv2 frame with landmarks
        """
        return draw_hand_landmarks_on_image(frame, result)


class FaceLandmarkExtractor(LandmarkExtractor):
    """
    Extracts face landmarks from a video

    :author: Johanna Schwarz
    """

    _NUMBER_OF_LANDMARKS = 478

    def __init__(self, model_path: str):
        """
        :param model_path: path to the mediapipe face landmark model
        """
        self.model_path = model_path

    def _create_landmarker(self) -> FaceLandmarker:
        """
        :returns: The mediapipe face landmark detector
        """
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_path),
            running_mode=RunningMode.VIDEO,
        )
        return FaceLandmarker.create_from_options(options)

    def mediapipe_to_features(
        self, landmark_results: list[FaceLandmarkerResult]
    ) -> np.ndarray:
        """
        Converts mediapipe face landmarks to features.
        The Normalized Landmarks are used for the output.

        :param landmarks: list of mediapipe landmark results
        :returns: np.ndarray of features
        """
        temporal_features = []
        for landmark_result in landmark_results:
            features = np.zeros((self._NUMBER_OF_LANDMARKS, 3)) - 1

            if not landmark_result.face_landmarks:
                temporal_features.append(features)
                continue

            features = np.array(
                list(
                    map(
                        lambda landmark: (
                            (
                                landmark.x,
                                landmark.y,
                                landmark.z,
                            )
                        ),
                        # we only have one face per frame
                        landmark_result.face_landmarks[0],
                    )
                )
            )
            temporal_features.append(features)

        return np.array(temporal_features)

    def _draw_landmarks_on_image(self, frame: np.ndarray, result: FaceLandmarkerResult):
        """
        Draws face landmarks on an image

        :param frame: cv2 frame
        :param result: mediapipe landmark result
        :returns: cv2 frame with landmarks
        """
        return draw_face_landmarks_on_image(frame, result)


class HolisticLandmarkExtractor(LandmarkExtractor):
    """
    Extracts holistic landmarks from a video

    :author: Johanna Schwarz
    """

    _NUMBER_OF_POSE_LANDMARKS = 33
    _NUMBER_OF_HAND_LANDMARKS = 21

    def __init__(self, extract=None):
        """
        :param extract: list of strings to specify which landmarks to extract. Available: pose, hand.
        """
        if extract is None:
            extract = ["pose", "hand"]

        self.extract = extract

    def _create_landmarker(self):
        """
        :returns: The mediapipe pose landmark detector
        """
        return mp.solutions.holistic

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

        with landmarker.Holistic(static_image_mode=False) as landmarker:
            for frame in frames:
                landmarker_result = landmarker.process(frame)

                landmark_results.append(landmarker_result)

                frame_timestamp_ms += 1000 / fps

        return landmark_results

    def _landmarks_to_features(self, landmarks: list[NormalizedLandmark]) -> np.ndarray:
        """
        Converts a list of mediapipe landmark to features

        :param landmark: mediapipe landmark
        :returns: np.ndarray of features
        """
        return np.array(
            list(
                map(
                    lambda landmark: (
                        (
                            landmark.x,
                            landmark.y,
                            landmark.z,
                        )
                    ),
                    landmarks,
                )
            )
        )

    def mediapipe_to_features(
        self, landmark_results: list[HolisticLandmarkerResult]
    ) -> np.ndarray:
        """
        Converts mediapipe holistic landmarks to features.
        The Normalized Landmarks are used for the output.
        Landmarks are ordered as follows: pose, left hand, right hand.
        Hand and/or pose landmarks are used in output depending on the extract parameter of the class.

        :param landmarks: list of mediapipe landmark results
        :returns: np.ndarray of features
        """
        if self.extract == ["pose"]:
            return self._mediapipe_to_pose_features(landmark_results)
        elif self.extract == ["hand"]:
            return self._mediapipe_to_hand_features(landmark_results)
        elif self.extract == ["pose", "hand"]:
            return self._mediapipe_to_hand_and_pose_features(landmark_results)

    def _mediapipe_to_hand_features(
        self,
        landmark_results: list[HolisticLandmarkerResult],
    ) -> np.ndarray:
        """
        Converts mediapipe holistic landmarks to features.
        Only the Normalized Hand Landmarks are used for the output.

        :param landmarks: list of mediapipe landmark results
        :returns: np.ndarray of features
        """
        temporal_features = []
        for landmark_result in landmark_results:
            features = np.zeros((2 * self._NUMBER_OF_HAND_LANDMARKS, 3)) - 1

            if landmark_result.left_hand_landmarks:
                features[: self._NUMBER_OF_HAND_LANDMARKS] = (
                    self._landmarks_to_features(
                        landmark_result.left_hand_landmarks.landmark
                    )
                )

            if landmark_result.right_hand_landmarks:
                features[
                    self._NUMBER_OF_HAND_LANDMARKS : self._NUMBER_OF_HAND_LANDMARKS * 2
                ] = self._landmarks_to_features(
                    landmark_result.right_hand_landmarks.landmark
                )

            temporal_features.append(features)

        return np.array(temporal_features)

    def _mediapipe_to_pose_features(
        self,
        landmark_results: list[HolisticLandmarkerResult],
    ) -> np.ndarray:
        """
        Converts mediapipe holistic landmarks to features.
        Only the Normalized Pose Landmarks are used for the output.

        :param landmarks: list of mediapipe landmark results
        :returns: np.ndarray of features
        """
        temporal_features = []
        for landmark_result in landmark_results:
            features = np.zeros((self._NUMBER_OF_POSE_LANDMARKS, 3)) - 1

            if landmark_result.pose_landmarks:
                features = self._landmarks_to_features(
                    landmark_result.pose_landmarks[0]
                )

            temporal_features.append(features)

        return np.array(temporal_features)

    def _mediapipe_to_hand_and_pose_features(
        self,
        landmark_results: list[HolisticLandmarkerResult],
    ) -> np.ndarray:
        """
        Converts mediapipe holistic landmarks to features.
        The Normalized Landmarks of pose and hand are used for the output.

        :param landmarks: list of mediapipe landmark results
        :returns: np.ndarray of features
        """
        temporal_features = []
        for landmark_result in landmark_results:
            features = (
                np.zeros(
                    (
                        self._NUMBER_OF_POSE_LANDMARKS
                        + self._NUMBER_OF_HAND_LANDMARKS
                        + self._NUMBER_OF_HAND_LANDMARKS,
                        3,
                    )
                )
                - 1
            )

            if landmark_result.pose_landmarks:
                features[: self._NUMBER_OF_POSE_LANDMARKS] = (
                    self._landmarks_to_features(landmark_result.pose_landmarks)
                )

            if landmark_result.left_hand_landmarks:
                features[
                    self._NUMBER_OF_POSE_LANDMARKS : self._NUMBER_OF_POSE_LANDMARKS
                    + self._NUMBER_OF_HAND_LANDMARKS
                ] = self._landmarks_to_features(landmark_result.left_hand_landmarks)

            if landmark_result.right_hand_landmarks:
                features[
                    self._NUMBER_OF_POSE_LANDMARKS
                    + self._NUMBER_OF_HAND_LANDMARKS : self._NUMBER_OF_POSE_LANDMARKS
                    + self._NUMBER_OF_HAND_LANDMARKS * 2
                ] = self._landmarks_to_features(landmark_result.right_hand_landmarks)

            temporal_features.append(features)

        return np.array(temporal_features)

    def _draw_landmarks_on_image(
        self, frame: np.ndarray, result: HolisticLandmarkerResult
    ):
        """
        Draws holistic landmarks on an image

        :param frame: cv2 frame
        :param result: mediapipe landmark result
        :returns: cv2 frame with landmarks
        """
        return draw_holistic_landmarks_on_image(frame, result)
