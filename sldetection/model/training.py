import logging
from pathlib import Path

from sldetection.preprocessing.dataset import SignLanguageDataset, parse_wlasl_map


def main():
    """
    Main function to start a training run.
    """

    wlasl_ground_truth = parse_wlasl_map(
        Path(
            "/Users/niklasrousset/University/Master/wise24/iml/WLASL/start_kit/WLASL_v0.3.json"
        )
    )

    dataset = SignLanguageDataset(
        [
            Path("data/preprocessed/wlasl/pose"),
            Path("data/preprocessed/wlasl/hand"),
        ],
        wlasl_ground_truth,
    )
    print(len(dataset))  # Output: 1
    print(dataset[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
