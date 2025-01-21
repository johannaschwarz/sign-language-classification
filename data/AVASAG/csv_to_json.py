import csv
import json

# Inorder to use the same pipeline as for the WLASL dataset, we need to convert the AVASAG dataset to the same format.

CSV_PATH = "AVASAG_100_v0.0.csv"
OUTPUT_PATH = "AVASAG_100_v0.0.json"

json_data = []
glosses = dict()

with open(CSV_PATH, "r") as csv_file:
    csv_reader = csv.DictReader(csv_file, delimiter=";")
    for row in csv_reader:
        video_id = row["video_id"]
        gloss = row["glosse_filter"]

        if gloss not in glosses:
            glosses[gloss] = []

        frame_dir = row["out_path_frames"].rsplit("/", 1)[1]

        instance_data = {
            "split": row["split"],
            "fps": row["fps"],
            "signer_id": row["signer_id"],
            "video_id": frame_dir,
            "frame_start": 1,
            "frame_end": -1,
        }

        glosses[gloss].append(instance_data)

for gloss, instances in glosses.items():
    json_data.append({"gloss": gloss, "instances": instances})

with open(OUTPUT_PATH, "w") as json_file:
    json.dump(json_data, json_file, indent=4)
