import argparse
import json
import logging
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from dotenv import load_dotenv
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from torch import nn
from torch.utils.data import DataLoader

from sldetection.model.encoder import Encoder
from sldetection.model.utils import select_device
from sldetection.preprocessing.dataset import (
    SignLanguageDataset,
    padded_collate,
    parse_target_map,
)

load_dotenv()

MODEL_CHECKPOINTS = Path("..", "models", "checkpoints")

if "LABEL_DATA" not in os.environ:
    raise ValueError(
        "Please set the environment variable LABEL_DATA "
        "to specify the path to the ground truth map file"
    )
LABEL_DATA_PATH = Path(os.getenv("LABEL_DATA"))


if "EXTRACTION_OUTPUT_DIR" not in os.environ:
    raise ValueError("Please set the environment variable EXTRACTION_OUTPUT_DIR")
DATA_PATH = Path(os.getenv("EXTRACTION_OUTPUT_DIR"))


def save_model_checkpoint(
    model: nn.Module, classes: list[str], feature_spec: list[str], base: Path
) -> None:
    """
    Saves a model and associated data into the checkpoints directory.

    :param model: The model to save
    :param classes: The classes the model was trained on
    :param feature_spec: The feature specification / landmark types of the model
    :param base: The base path to store the model

    :author: Niklas Rousset, Johanna Schwarz
    """
    torch.save(
        model.state_dict(),
        base / "parameters.pth",
    )

    with (base / "model.json").open("w") as f:
        json.dump(
            {
                "model_class": model.__class__.__name__,
                "num_features": model.in_features,
                "num_heads": model.num_heads,
                "num_classes": len(classes),
                "model_path": str(Path(*base.parts[1:]) / "parameters.pth"),
                "classes": classes,
                "feature_spec": feature_spec,
            },
            f,
        )


def train_loop(
    model: nn.Module,
    train_dataset: SignLanguageDataset,
    test_dataset: SignLanguageDataset,
    epochs: int,
    batch_size: int,
    lr: float = 0.001,
) -> None:
    """
    Train the given model on the given dataset for the given number of epochs.

    :param model: The model to train
    :param train_dataset: The dataset to train on
    :param test_dataset: The dataset to evaluate on
    :param epochs: The number of epochs to train for
    :param batch_size: The batch size to use
    :param lr: The learning rate to use

    :authors: Johanna Schwarz, Niklas Rousset
    """
    device = select_device()
    model.to(device)
    model.train()

    # NOTE: shuffle=True is very important here, otherwise the model will not learn!
    data_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=padded_collate
    )

    # optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss().to(device)

    losses = []
    for epoch in range(1, epochs + 1):
        if (epoch - 1) % 5 == 0:
            eval_model(
                model,
                test_dataset,
                show_confusion_matrix=False,
                batch_size=batch_size,
                only_accuracy=True,
            )
            model.train()

        for features, mask, target in data_loader:
            # mask = (features == -8.0).to(device)
            mask = mask.to(device)
            features = features.to(device).float()
            target = target.to(device)

            optimizer.zero_grad()
            output = model(features, mask)

            loss = loss_fn(output, target)
            losses.append(loss.item())

            loss.backward()
            optimizer.step()

        logging.info(f"--- Epoch {epoch}, Avg Loss: {round(np.mean(losses), 2)} ---")
    eval_model(
        model,
        test_dataset,
        show_confusion_matrix=False,
        batch_size=batch_size,
        only_accuracy=True,
    )


def eval_model(
    model: nn.Module,
    dataset: SignLanguageDataset,
    show_confusion_matrix: bool = True,
    batch_size: int = 64,
    only_accuracy: bool = False,
    base: Path | None = MODEL_CHECKPOINTS,
) -> None:
    """
    Evaluate the given model on the given dataset.

    :param model: The model to evaluate
    :param dataset: The dataset to evaluate on
    :param show_confusion_matrix: If True, a confusion matrix will be shown
    :param batch_size: The batch size to use
    :param only_accuracy: If True, only the accuracy will be printed
    :param base: The base path to store the model

    :author: Johanna Schwarz, Niklas Rousset
    """
    device = select_device()
    model.to(device)
    model.eval()

    data_loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, collate_fn=padded_collate
    )

    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for features, mask, target in data_loader:
            # mask = (features == -8.0).to(device)
            mask = mask.to(device)
            features = features.to(device).float()
            target = target.to(device)

            output = model(features, mask).cpu().numpy()
            predicted = np.argmax(output, axis=1)

            all_targets.extend(target.cpu().numpy())
            all_predictions.extend(predicted)

    if only_accuracy:
        logging.info(
            f"Accuracy: {classification_report(all_targets, all_predictions, output_dict=True, zero_division=0.0)['accuracy']}"
        )
    else:
        logging.info(
            "\n"
            + classification_report(
                all_targets,
                all_predictions,
                zero_division=0.0,
                target_names=dataset.classes,
            )
        )

    if show_confusion_matrix:
        fig, ax = plt.subplots(figsize=(30, 30))
        ConfusionMatrixDisplay.from_predictions(
            all_targets,
            all_predictions,
            ax=ax,
            display_labels=dataset.classes,
            xticks_rotation="vertical",
            cmap="Blues",
        )
        plt.show()

        # store confusion matrix plot in model directory
        if base:
            fig.savefig(
                base / "confusion_matrix.png",
                dpi=100,
                bbox_inches="tight",
                pad_inches=0,
            )


def main():
    """
    Main function to start a training run.

    :authors: Johanna Schwarz, Niklas Rousset
    """

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-e",
        "--epochs",
        type=int,
        default=150,
        help="Number of epochs to train the model",
    )
    parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=1,
        help="Batch size to use for training",
    )
    parser.add_argument(
        "-lr",
        "--learning-rate",
        type=float,
        default=0.001,
        help="Learning rate to use for training",
    )
    args = parser.parse_args()

    ground_truth = parse_target_map(LABEL_DATA_PATH)

    data_paths = [
        Path(DATA_PATH, "pose"),
        Path(DATA_PATH, "hand_single_landmarker"),
        # Path(DATA_PATH, "face"),
    ]

    train = data = SignLanguageDataset(
        data_paths,
        ground_truth,
        split="train",
    )

    val = SignLanguageDataset(
        data_paths,
        ground_truth,
        split="val",
    )

    test = SignLanguageDataset(
        data_paths,
        ground_truth,
        split="test",
    )

    if len(train) == 0:
        raise ValueError("Your dataset is empty, there is nothing to learn from it.")

    logging.info(f"Selected dataset: {DATA_PATH.parts[-1]}")
    logging.info(f"Train data count: {len(train)}")
    logging.info(f"Validation data count: {len(val)}")
    logging.info(f"Test data count: {len(test)}")
    logging.info(f"Feature vector size: {data[0][0].shape[1]}")

    model = Encoder(data[0][0].shape[1], len(data.classes), num_heads=6)
    # model = Transformer(data[0][0].shape[1], len(data.classes), num_heads=6)
    # model = SPOTER(len(data.classes), train[0][0].shape[1], 6)
    # model = SPOTER_NoPE_batchFirst(len(data.classes), train[0][0].shape[1], 8)
    # args.batch_size = 1  # spoter in its current form only supports batch size 1

    logging.info(
        f"Starting training... (Epochs: {args.epochs}, Batch-Size: {args.batch_size}, Learning-Rate: {args.learning_rate})"
    )
    train_loop(model, train, val, args.epochs, args.batch_size, args.learning_rate)

    # save and evaluate model
    MODEL_CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    base = (
        MODEL_CHECKPOINTS / f"checkpoint_{datetime.now().strftime('%d_%m_%Y_%H_%M_%S')}"
    )
    base.mkdir(parents=True, exist_ok=True)

    save_model_checkpoint(
        model=model,
        classes=data.classes,
        feature_spec=[landmark_type.name for landmark_type in data_paths],
        base=base,
    )

    logging.info("Starting evaluation...")
    eval_model(model, test, batch_size=args.batch_size, base=base)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
