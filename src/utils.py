import pandas as pd
import numpy as np
import os


def load_label_map(csv_path):
    # Reads the CSV file and creates a dictionary mapping filenames to labels.
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Label file not found: {csv_path}")

    # Read CSV
    df = pd.read_csv(csv_path, header=None, usecols=[0, 1], names=['filename', 'label'])

    # Ensure filenames in dictionary are strings and stripped of whitespace
    df['filename'] = df['filename'].astype(str).str.strip()
    df['label'] = df['label'].astype(str).str.strip()

    label_dict = dict(zip(df['filename'], df['label']))
    unique_labels = sorted(df['label'].unique())
    label_to_id = {label: i for i, label in enumerate(unique_labels)}
    id_to_label = {i: label for label, i in label_to_id.items()}

    print(f"[Utils] Found {len(unique_labels)} unique action classes.")
    return label_dict, label_to_id, id_to_label


def get_ordered_labels(video_files_path_list, label_dict, label_to_id):
    # Generates a list of numeric labels corresponding exactly to the order of video_files.
    encoded_labels = []
    valid_indices = []

    print(f"[Utils] Aligning labels for {len(video_files_path_list)} files...")

    for idx, video_path in enumerate(video_files_path_list):
        full_filename = os.path.basename(video_path)

        filename_no_ext = os.path.splitext(full_filename)[0]

        if full_filename in label_dict:
            key_to_use = full_filename
        elif filename_no_ext in label_dict:
            key_to_use = filename_no_ext
        else:
            print(
                f"[Warning] Label not found for file: {full_filename} (tried looking for '{filename_no_ext}' too). Skipping...")
            continue

        label_str = label_dict[key_to_use]
        label_id = label_to_id[label_str]
        encoded_labels.append(label_id)
        valid_indices.append(idx)

    return np.array(encoded_labels), valid_indices