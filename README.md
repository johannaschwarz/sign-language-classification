# ws24-team-01 - Accessible Sign Language

## Setup

Requirements:

- Python 3.11

Recommended Tools:

- [poetry](https://python-poetry.org/)
- [go-task](https://taskfile.dev/installation/)

### Installing requirements

#### Install python dependencies with poetry

This command automatically installs the dependencies in the sldetection and server subdirectories

```bash
task install
```

_Hint: if poetry doesn't find your python3.11 installation you can use_ `poetry env use <path to python3.11>` _in the subdirectories /sldetection and /server._

#### Download other requirements (mediapipe models)

```bash
task setup
```

### Data

Check the [data directory](https://git.rz.uni-augsburg.de/hcm-git-course-iml/ws24-team-01/-/tree/main/data) for information on the datasets we used and how to use the data in the project.

### Setup for preprocessing and training

Create a .env file in the **root directory** that contains information about where raw video data is stored and where the preprocessing steps should store extracted data.

```bash
VIDEO_DATA_DIR=#e.g. path to datset videos
LABEL_DATA=#e.g. path to dataset JSON file
EXTRACTION_OUTPUT_DIR=./data/preprocessed/wlasl
```

## Execute

These commands should be run in the root directory of the project.

### User Interface

#### Run Server

Note: There has to be a trained model located at `models/inference_model.json` as described in the [training section](https://git.rz.uni-augsburg.de/hcm-git-course-iml/ws24-team-01#training) below.

```bash
task server:run
```

#### Run Frontend Client

**Note:** The frontend only supports video recording in Chromium-based browsers or Safari. Firefox can't record mp4 videos, and webm support wasn't added to this application.

```bash
task client:run
```

### Model

#### Preprocessing

Extract landmarks from videos:

```bash
task model:preprocess -- pose hand
```

#### Test or validate the extraction by drawing landmarks on the video.

The video file is expected to be stored in the `VIDEO_DATA_DIR`.

```bash
task model:draw -- -e pose hand -f 66246.mp4
```

#### Training

```bash
task model:train
task model:train -- --help
```

Models will be stored in `models/checkpoints`.
If you want to use a model for inference, copy the `model.json` file from the respective checkpoint to `models/inference_model.json`

#### Evaluating

To reproduce metrics and the confusion matrix after training, you can use the following task:

```bash
task model:evaluate -- -m models/asl_inference_model.json --split test
```

#### Inference

The video file is expected to be stored in the `VIDEO_DATA_DIR`.

```bash
task model:inference -- 66246.mp4
```
