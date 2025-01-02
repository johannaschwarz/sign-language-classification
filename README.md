# ws24-team-01 - Accessible Sign Language

## Setup

Requirements:

- Python 3.11

Recommended Tools:

- [poetry](https://python-poetry.org/)
- [go-task](https://taskfile.dev/installation/)

```bash
# install python project and dependencies (has to be executed in the sldetection and server subdirectories)
poetry install
# download other requirements (mediapipe models)
task setup
```

### Setup for preprocessing and training

Create an .env file in the **sldetection subdirectory** that contains information about where raw video data is stored and where the preprocessing steps should store extracted data.

```bash
VIDEO_DATA_DIR=#e.g. path to wlasl videos
LABEL_DATA=#e.g. path to wlasl JSON file
EXTRACTION_OUTPUT_DIR=./data/preprocessed/wlasl
```

## Execute

### Preprocessing

```bash
task preprocess -- pose hand
```

#### Validate by drawing landmarks on video

```bash
task draw -- -e pose hand -f 66246.mp4
```

### Training

```bash
task train
```

## Documentation

- [Dataset "research"](docs/datasets.md)