import os
import glob
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import load_label_map
_original_torch_load = torch.load


def safe_torch_load(*args, **kwargs):
    # If weights_only is not specified, force it to False to allow loading complex objects
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)


# Override the system torch.load
torch.load = safe_torch_load

# Configuration
TEST_DATA_PATH = 'test_data.npy'
TEST_FILENAMES_PATH = 'test_filenames.npy'
MODEL_PATH = 'best_model.pth'
LABEL_CSV_PATH = '../Final Project dataset/annotations/train_set_labels.csv'
OUTPUT_FILE = 'test_set_labels.csv'

# Hyperparameters
INPUT_DIM = 99
HIDDEN_DIM = 256
LAYER_NUM = 3
SEQ_LEN = 60
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# Model Definition
class SelfAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(SelfAttention, self).__init__()
        self.hidden_dim = hidden_dim

        # Attention weights layer
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, encoder_outputs):
        # encoder_outputs shape: [Batch, Seq_Len, Hidden_Dim]
        energy = self.projection(encoder_outputs)  # [Batch, Seq, 1]
        weights = F.softmax(energy.squeeze(-1), dim=1)  # [Batch, Seq]
        # Weighted sum
        outputs = (encoder_outputs * weights.unsqueeze(-1)).sum(dim=1)
        return outputs, weights


class SkeletonLSTMAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_num, output_dim):
        super(SkeletonLSTMAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.layer_num = layer_num

        # Bi-directional LSTM
        self.lstm = nn.LSTM(input_dim, hidden_dim, layer_num,
                            batch_first=True, bidirectional=True,
                            dropout=0.5)

        # Attention Layer
        self.attention = SelfAttention(hidden_dim * 2)

        # Classification Head
        self.fc = nn.Sequential(
            nn.BatchNorm1d(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        self.lstm.flatten_parameters()
        lstm_out, _ = self.lstm(x)

        # Apply Attention Mechanism
        context_vector, attn_weights = self.attention(lstm_out)

        # Final Classification
        prediction = self.fc(context_vector)
        return prediction


# Prediction
def predict():
    print(f"[Info] Using device: {DEVICE}")

    # Load Data
    if not os.path.exists(TEST_DATA_PATH):
        print(f"[Error] {TEST_DATA_PATH} not found. Please run 'pre-processing.py test' first!")
        return

    print("[Info] Loading test data...")
    test_data = np.load(TEST_DATA_PATH)
    test_filenames = np.load(TEST_FILENAMES_PATH)

    # Convert to Tensor
    raw_tensor = torch.FloatTensor(test_data)

    # Data Normalization
    print("[Info] Normalizing data")

    # Reshape -> (N, 60, 33, 3)
    N, T, D = raw_tensor.shape
    x_reshaped = raw_tensor.view(N, T, 33, 3)

    # Calculate center of mass for each frame
    center = torch.mean(x_reshaped, dim=2, keepdim=True)  # (N, T, 1, 3)

    # Subtract center
    x_normalized = x_reshaped - center

    # Flatten back to (N, 60, 99)
    test_tensor = x_normalized.view(N, T, 99).to(DEVICE)

    print(f"[Info] Test data shape: {test_tensor.shape}")

    # Load Label Mappings
    try:
        # Load the basic mapping from utils
        _, label_to_id, id_to_label = load_label_map(LABEL_CSV_PATH)
        num_classes = len(label_to_id)
        print(f"[Info] Loaded {num_classes} classes from training labels.")
        df_labels = pd.read_csv(LABEL_CSV_PATH, header=None)
        label_to_official_id = dict(zip(df_labels[1].str.strip(), df_labels[2]))

    except FileNotFoundError:
        print(f"[Error] Could not find {LABEL_CSV_PATH}. Please make sure the label CSV is present.")
        return

    # Load Model
    print(f"[Info] Loading model from {MODEL_PATH}...")
    model = SkeletonLSTMAttention(INPUT_DIM, HIDDEN_DIM, LAYER_NUM, num_classes)

    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    except RuntimeError as e:
        print("[Error] Model architecture mismatch! Make sure Hidden Dim matches the trained model.")
        print(e)
        return

    model.to(DEVICE)
    model.eval()

    # Inference
    print("[Info] Starting inference...")

    BATCH_SIZE_TEST = 32
    all_predicted_ids = []

    with torch.no_grad():
        dataset_size = test_tensor.size(0)
        for i in range(0, dataset_size, BATCH_SIZE_TEST):
            batch_input = test_tensor[i: i + BATCH_SIZE_TEST]
            outputs = model(batch_input)
            _, predicted_ids = torch.max(outputs, 1)
            all_predicted_ids.extend(predicted_ids.cpu().numpy())

    # Build Results List
    results = []
    for filename, pred_id in zip(test_filenames, all_predicted_ids):
        label_str = id_to_label[pred_id]
        official_id = label_to_official_id[label_str]
        results.append([filename, label_str, official_id])

    # Save to CSV
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_FILE, index=False, header=False)

    print(f"[Success] Predictions saved to {OUTPUT_FILE}")
    print(f"Preview (First 5 rows):")
    print(df.head())


if __name__ == "__main__":
    predict()