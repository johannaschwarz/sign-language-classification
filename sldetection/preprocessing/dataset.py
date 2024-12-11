import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class VideoData:
    """
    Dataclass to store the features extracted from a video

    :author: Niklas Rousset
    """

    video_id: str
    gloss: str
    frame_start: int
    frame_end: int


class SignLanguageDataset(Dataset):
    """
    Dataset class for the sign language detection task.
    The dataset is based on the landmark features extracted from sign-language videos.
    It takes a list of paths to directories containing different types of landmarks extracted from the videos.
    Each feature vector will be a concatenation of the different landmarks.
    """

    def __init__(
        self,
        feature_paths: list[Path],
        ground_truth: list[VideoData],
        transform=None,
        target_transform=None,
    ) -> None:
        """
        :param feature_paths: List of paths to directories containing the features extracted from the videos
        :param ground_truth: List of VideoData objects containing the ground truth information and the video IDs
        :param transform: Optional transform to be applied to the features
        :param target_transform: Optional transform to be applied to the target

        :author: Niklas Rousset
        """

        self.transform = transform
        self.target_transform = target_transform

        self._feature_paths = feature_paths
        self._videos: list[VideoData] = []

        for video in ground_truth:
            if all(
                Path(f"{feature_path}/{video.video_id}.npy").exists()
                for feature_path in feature_paths
            ):
                self._videos.append(video)

    def __len__(self) -> int:
        """
        Get the number of videos in the dataset

        :return: Number of videos in the dataset
        """
        return len(self._videos)

    def __getitem__(self, idx):
        """
        Get the features and the target for a given index.
        If the dataset was initialized with transforms, the features and target will be transformed accordingly.

        :param idx: Index of the video
        :return: Tuple of features and target

        :author: Niklas Rousset
        """
        features = torch.tensor(
            [
                np.load(f"{feature_path}/{self._videos[idx].video_id}.npy")
                for feature_path in self._feature_paths
            ]
        )
        target = self._videos[idx].gloss
        if self.transform:
            features = self.transform(features)
        if self.target_transform:
            target = self.target_transform(target)
        return features, target


def parse_wlasl_map(path: Path) -> list[VideoData]:
    """
    Parse the ground truth map file of the WLASL dataset

    :param path: Path to the ground truth map file
    :return: List of VideoData objects

    :author: Niklas Rousset
    """

    wlasl = json.loads(path.read_text())

    video_data = []
    for gloss in wlasl:
        for video in gloss["instances"]:
            video_data.append(
                VideoData(
                    video_id=video["video_id"],
                    gloss=gloss,
                    frame_start=video["frame_start"],
                    frame_end=video["frame_end"],
                )
            )
    return video_data
