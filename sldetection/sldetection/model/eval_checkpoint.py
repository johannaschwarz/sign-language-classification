import argparse
import logging
from pathlib import Path

from sldetection.model.inference import Inferrer
from sldetection.model.training import DATA_PATH, LABEL_DATA_PATH, eval_model
from sldetection.preprocessing.dataset import SignLanguageDataset, parse_target_map


def main():
    """
    Main function for inference on a dataset split.

    :authors: Niklas Rousset
    """

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        required=True,
        help="Path to the model spec file",
    )
    parser.add_argument(
        "-s",
        "--split",
        nargs="+",
        choices=["train", "val", "test"],
        required=True,
        help="Dataset split (train, val, test)",
    )
    args = parser.parse_args()

    model_spec_path = Path(args.model)
    if not model_spec_path.is_absolute():
        # Assume the model spec path is relative to the root of the repository
        model_spec_path = Path("..") / model_spec_path

    inferrer = Inferrer(model_spec_path)

    data_paths = [
        Path(DATA_PATH, landmark_type) for landmark_type in inferrer.extractors
    ]

    ground_truth = parse_target_map(LABEL_DATA_PATH)
    dataset = SignLanguageDataset(
        data_paths,
        ground_truth,
        split=args.split,
        classes=inferrer.classes,
    )

    eval_model(
        inferrer.model,
        dataset=dataset,
        batch_size=4,
        show_confusion_matrix=True,
        base=None,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    main()
