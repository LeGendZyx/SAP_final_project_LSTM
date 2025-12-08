import os
import glob
import cv2
import mediapipe as mp
import numpy as np
import argparse

# Initialize MediaPipe
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, model_complexity=1)

# Set fixed sequence length
MAX_SEQ_LEN = 60


def process_sequence(sequence):
    # Pad or truncate the sequence to match max sequence length.
    seq_len = len(sequence)
    if seq_len == 0:
        return np.zeros((MAX_SEQ_LEN, 99))

    sequence = np.array(sequence)

    if seq_len >= MAX_SEQ_LEN:
        # Truncate
        return sequence[:MAX_SEQ_LEN, :]
    else:
        # Pad with zeros
        padding = np.zeros((MAX_SEQ_LEN - seq_len, 99))
        return np.vstack((sequence, padding))


def extract_skeleton_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    video_sequence = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR to RGB for MediaPipe
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # Extract landmarks
        frame_landmarks = []
        if results.pose_landmarks:
            for lm in results.pose_landmarks.landmark:
                frame_landmarks.extend([lm.x, lm.y, lm.z])
            video_sequence.append(frame_landmarks)
        else:
            # If no skeleton detected, fill with 99 zeros
            video_sequence.append([0] * 99)

    cap.release()
    return process_sequence(video_sequence)


def main():
    # Set up command line argument parser
    parser = argparse.ArgumentParser(description='Pre-process video data for LSTM model.')
    parser.add_argument('dataset', type=str, choices=['train', 'test'],
                        help='Dataset to pre-process: "train" or "test".')
    args = parser.parse_args()

    # Set paths and filenames based on arguments
    if args.dataset == 'train':
        video_folder = os.path.join("..", "Final Project dataset", "train_set")
        output_prefix = "train"
    elif args.dataset == 'test':
        video_folder = os.path.join("..", "Final Project dataset", "test_set")
        output_prefix = "test"

    print(f"[Info] Starting pre-processing for {args.dataset} set...")

    if not os.path.exists(video_folder):
        print(f"[Error] Video folder does not exist: {video_folder}")
        return

    # Sort files to ensure consistent order
    video_files = sorted(glob.glob(os.path.join(video_folder, '*.avi')))

    # Extract just the filenames (e.g., "CID01_SID01_VID01.avi") for saving
    filenames = [os.path.basename(f) for f in video_files]

    print(f"[Info] Found {len(video_files)} video files. Starting extraction...")

    all_data = []
    for video_path in video_files:
        print(f"Processing: {os.path.basename(video_path)}", end="\n", flush=True)
        skeleton = extract_skeleton_from_video(video_path)
        all_data.append(skeleton)

    all_data_np = np.array(all_data)

    # Save results
    np.save(f'{output_prefix}_data.npy', all_data_np)
    np.save(f'{output_prefix}_filenames.npy', filenames)
    print(f"[Success] Data saved to {output_prefix}_data.npy and {output_prefix}_filenames.npy")

if __name__ == "__main__":
    main()