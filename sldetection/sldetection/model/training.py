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
from torch.utils.data import DataLoader, random_split

from sldetection.model.baseline import BaselineTransformer
from sldetection.preprocessing.dataset import (
    SignLanguageDataset,
    padded_collate,
    parse_wlasl_map,
)

load_dotenv()

MODEL_CHECKPOINTS = Path("models", "checkpoints")

if "LABEL_DATA" not in os.environ:
    raise ValueError(
        "Please set the environment variable LABEL_DATA "
        "to specify the path to the ground truth map file"
    )
LABEL_DATA_PATH = Path(os.getenv("LABEL_DATA"))


def _select_device() -> torch.device:
    """
    Selects the best possible device for torch operations.

    :return: The preferred device depending on the hardware.

    :author: Niklas Rousset
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_model_checkpoint(model: nn.Module) -> None:
    """
    Saves a model state into the checkpoints directory.

    :author: Niklas Rousset
    """
    MODEL_CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    torch.save(
        model.state_dict(),
        MODEL_CHECKPOINTS
        / f"checkpoint_{datetime.now().strftime('%d_%m_%Y_%H_%M_%S')}.pth",
    )


def train_loop(
    model: nn.Module,
    train_dataset: SignLanguageDataset,
    test_dataset: SignLanguageDataset,
    epochs: int,
    batch_size: int,
) -> None:
    """
    Train the given model on the given dataset for the given number of epochs.

    :param model: The model to train
    :param train_dataset: The dataset to train on
    :param test_dataset: The dataset to evaluate on
    :param epochs: The number of epochs to train for
    :param batch_size: The batch size to use

    :authors: Johanna Schwarz, Niklas Rousset
    """
    device = _select_device()
    model.to(device)
    model.train()

    data_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=padded_collate
    )

    # optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss().to(device)

    losses = []
    accuracies = []
    for epoch in range(1, epochs + 1):
        if epoch % 100 == 0:
            eval_model(model, test_dataset)
            model.train()

        for features, target in data_loader:
            features = features.to(device).float()
            target = target.to(device)

            optimizer.zero_grad()
            output = model(features)

            loss = loss_fn(output, target)
            losses.append(loss.item())

            loss.backward()
            optimizer.step()

            # Calculate accuracy
            # TODO: replace with classification report for more accurate results
            _, predicted = torch.max(output, 1)
            correct = (predicted == target).sum().item()
            accuracy = correct / target.size(0)
            accuracies.append(accuracy)

        logging.info(
            f"Epoch {epoch}, Avg Loss: {np.mean(losses)}, Avg Acc: {np.mean(accuracies)}"
        )


def eval_model(model: nn.Module, dataset: SignLanguageDataset) -> None:
    """
    Evaluate the given model on the given dataset.

    :param model: The model to evaluate
    :param dataset: The dataset to evaluate on

    :author: Johanna Schwarz, Niklas Rousset
    """
    device = _select_device()
    model.to(device)
    model.eval()

    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size=len(dataset), shuffle=False, collate_fn=padded_collate
    )

    features, target = next(iter(data_loader))
    features = features.to(device)
    target_classes = target.cpu().numpy()

    output = model(features).detach().cpu().numpy()

    predicted = np.argmax(output, axis=1)

    logging.info(classification_report(target_classes, predicted))
    ConfusionMatrixDisplay.from_predictions(target_classes, predicted)

    plt.show()


def main():
    """
    Main function to start a training run.

    :authors: Johanna Schwarz, Niklas Rousset
    """

    wlasl_ground_truth = parse_wlasl_map(LABEL_DATA_PATH)

    dataset = SignLanguageDataset(
        [
            Path("data/preprocessed/wlasl/pose"),
            Path("data/preprocessed/wlasl/hand"),
        ],
        wlasl_ground_truth,
    )

    if len(dataset) == 0:
        raise ValueError("Your dataset is empty, there is nothing to learn from it.")

    train, test = random_split(dataset, [0.8, 0.2])

    model = BaselineTransformer(dataset[0][0].shape[1], len(dataset.classes))

    logging.info("Starting training...")

    train_loop(model, train, test, 1000, 64)

    save_model_checkpoint(model)

    logging.info("Starting evaluation...")
    eval_model(model, test)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
