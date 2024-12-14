import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from sldetection.preprocessing.dataset import SignLanguageDataset, parse_wlasl_map

load_dotenv()
LABEL_DATA_PATH = Path(os.getenv("LABEL_DATA"))


def main():
    """
    Main function to start a training run.
    """

    wlasl_ground_truth = parse_wlasl_map(LABEL_DATA_PATH)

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
