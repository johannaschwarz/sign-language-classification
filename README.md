# ws24-team-01 - Accessible Sign Language

TODO!

## Setup

Requirements:

- Python 3.11

Recommended Tools:

- [poetry](https://python-poetry.org/)
- [go-task](https://taskfile.dev/installation/)

```bash
# install python project and dependencies
poetry install
# download other requirements (mediapipe models)
task setup
```

### Setup for preprocessing and training

Create an .env file that contains information about where raw video data is stored and where the preprocessing steps should store extracted data.

```bash
VIDEO_DATA_DIR=#e.g. path to wlasl videos
EXTRACTION_OUTPUT_DIR=./data/preprocessed/wlasl
```


## Execute

```bash
poetry run python sldetection.preprocessing.pipeline
```


## Documentation

- [Dataset "research"](docs/datasets.md)