from pathlib import Path

from sldetection.preprocessing.landmark_extractor import PoseExtractor
from sldetection.preprocessing.utils import extract_frames_from_video

model_path = Path("./models/mediapipe/pose_landmarker_heavy.task")

extractor = PoseExtractor(str(model_path))

frames, fps = extract_frames_from_video(
    Path("../data/WLASL/start_kit/videos/13326.mp4")
)
print("fps: ", fps)

features = extractor.extract_landmarks_from_video(frames, fps)

print("Extracted features:")
print(features.shape)

print("Creating output video with landmarks at test.mp4...")
extractor.create_output_video_with_landmarks(frames, fps, "test.mp4")
