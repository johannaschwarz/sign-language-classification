import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


@dataclass
class VideoData:
    """
    Dataclass to store the features extracted from a video

    frame_start and frame_end are the start and end frames of the gloss in the video.
    These values are 0-indexed and frame_end is exclusive.
    If frame_end is -1, the gloss is present until the end of the video.

    :author: Niklas Rousset
    """

    video_id: str
    gloss: str
    frame_start: int
    frame_end: int
    split: str


class SignLanguageDataset(Dataset):
    """
    Dataset class for the sign language detection task.
    The dataset is based on the landmark features extracted from sign-language videos.
    It takes a list of paths to directories containing different types of landmarks extracted from the videos.
    Each feature vector will be a concatenation of the different landmarks.
    """

    KEEP_LANDMARKS = {
        "pose": [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
        "face": [
            # right brow
            70,
            63,
            105,
            66,
            107,
            46,
            53,
            52,
            65,
            55,
            # left brow
            285,
            295,
            282,
            283,
            276,
            300,
            293,
            334,
            296,
            336,
            # right eye
            33,
            7,
            163,
            144,
            145,
            153,
            154,
            155,
            133,
            246,
            161,
            160,
            159,
            158,
            157,
            173,
            470,
            471,
            469,
            172,
            468,
            # left eye
            362,
            385,
            387,
            388,
            466,
            388,
            387,
            386,
            385,
            384,
            398,
            384,
            385,
            386,
            387,
            398,
            473,
            476,
            477,
            474,
            475,
            # mouth
            61,
            146,
            91,
            181,
            84,
            17,
            314,
            405,
            321,
            375,
            291,
            185,
            40,
            39,
            37,
            0,
            267,
            269,
            270,
            409,
            78,
            95,
            88,
            178,
            87,
            14,
            317,
            402,
            318,
            324,
            308,
            191,
            80,
            82,
            81,
            13,
            312,
            311,
            310,
            415,
        ],
    }

    def __init__(
        self,
        feature_paths: list[Path],
        ground_truth: list[VideoData],
        split: list[str] | str | None = None,
        transform=None,
        target_transform=None,
        classes: list[str] | None = None,
    ) -> None:
        """
        :param feature_paths: List of paths to directories containing the features extracted from the videos
        :param ground_truth: List of VideoData objects containing the ground truth information and the video IDs
        :param split: Optional split to filter the videos
        :param transform: Optional transform to be applied to the features
        :param target_transform: Optional transform to be applied to the target
        :param classes: Optional list of classes. Can be used to specify class indices.

        :author: Niklas Rousset
        """

        self.transform = transform
        self.target_transform = target_transform

        self._feature_paths = feature_paths
        self._videos: list[VideoData] = []

        for video in ground_truth:
            if split and (
                (isinstance(split, str) and video.split != split)
                or (isinstance(split, list) and video.split not in split)
            ):
                continue
            if all(
                Path(f"{feature_path}/{video.video_id}.npy").exists()
                and np.load(Path(f"{feature_path}/{video.video_id}.npy")).size > 0
                for feature_path in feature_paths
            ):
                self._videos.append(video)

        self.classes = list(set(video.gloss for video in self._videos))
        if classes:
            if set(classes) != set(self.classes):
                raise ValueError(
                    "The provided classes do not match the classes in the dataset"
                )
            self.classes = classes

    def __len__(self) -> int:
        """
        Get the number of videos in the dataset

        :return: Number of videos in the dataset
        """
        return len(self._videos)

    @staticmethod
    def landmarks_to_features(
        landmarks_per_type: list[np.ndarray], feature_types: list[str]
    ) -> torch.Tensor:
        """
        Convert landmarks to features

        :param landmarks: List of landmarks, with an array for each type of landmark
        :return: Features

        :author: Niklas Rousset
        """
        frames = len(landmarks_per_type[0])
        if not all(f.shape[0] == frames for f in landmarks_per_type):
            raise ValueError(
                "All feature vectors must have the same length / number of frames"
            )

        features = []
        for i, landmarks in enumerate(landmarks_per_type):
            # replace -1 values with 0
            landmarks = np.where(landmarks == -1, 0, landmarks)
            keep = SignLanguageDataset.KEEP_LANDMARKS.get(feature_types[i])

            if keep:
                features.append(landmarks[:, keep, :])
            else:
                features.append(landmarks)

        features = [torch.from_numpy(l) for l in features]

        features = torch.cat(features, dim=1)
        features = features.to(torch.float32)

        features = features.reshape(
            features.shape[0], features.shape[1] * features.shape[2]
        )

        # drop Z coordinate
        features = features.view(features.shape[0], -1, 3)[:, :, :2].reshape(
            features.shape[0], -1
        )

        # map coordinate value range from 0 - 1 to -0.5 - 0.5
        features = features - 0.5

        return features

    def __getitem__(self, idx) -> tuple[torch.Tensor, int]:
        """
        Get the features and the target for a given index.
        If the dataset was initialized with transforms, the features and target will be transformed accordingly.

        :param idx: Index of the video
        :return: Tuple of features and target identifier

        :author: Niklas Rousset
        """
        video_data = self._videos[idx]

        features_per_type = [
            np.load(f"{feature_path}/{video_data.video_id}.npy")
            for feature_path in self._feature_paths
        ]
        feature_types = [feature_path.parts[-1] for feature_path in self._feature_paths]

        features = self.landmarks_to_features(features_per_type, feature_types)

        start_frame = 0 if video_data.frame_start < 0 else video_data.frame_start
        end_frame = (
            len(features) if video_data.frame_end == -1 else video_data.frame_end
        )

        frames = len(features_per_type[0])
        if 0 <= start_frame < end_frame < frames:
            features = features[start_frame:end_frame]

        target = video_data.gloss
        if self.transform:
            features = self.transform(features)
        if self.target_transform:
            target = self.target_transform(target)

        # target to tensor transformation is needed for spoter
        return features, torch.tensor([self.classes.index(target)])


def padded_collate(batch: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Batches containing time series data of different lengths need to be padded to the same length.

    :param batch: List of tuples containing the features and the target
    :return: Tuple of padded features, mask and targets

    :author: Niklas Rousset
    """
    features, targets = zip(*batch)
    features = pad_sequence(features, padding_value=-8.0, batch_first=True)
    mask = (features == -8.0).any(dim=-1)

    targets = torch.tensor(targets)
    return features, mask, targets


def parse_target_map(path: Path) -> list[VideoData]:
    """
    Parse the ground truth map file of a dataset

    :param path: Path to the ground truth map file
    :return: List of VideoData objects

    :author: Niklas Rousset
    """

    target_map = json.loads(path.read_text())
    video_data = []
    for gloss in target_map:
        for video in gloss["instances"]:
            video_data.append(
                VideoData(
                    video_id=video["video_id"],
                    gloss=gloss["gloss"],
                    frame_start=video["frame_start"] - 1,  # wlasl is 1-indexed
                    frame_end=video["frame_end"] - 1,
                    split=video["split"],
                )
            )
    return video_data
