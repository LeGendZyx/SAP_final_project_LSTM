import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import StepLR
import numpy as np
import os
from utils import load_label_map, get_ordered_labels

# Configuration
TRAIN_DATA_PATH = 'train_data.npy'
TRAIN_FILENAMES_PATH = 'train_filenames.npy'
LABEL_CSV_PATH = r"..\Final Project dataset\annotations\train_set_labels.csv"

# Hyperparameters
INPUT_DIM = 99
HIDDEN_DIM = 256
LAYER_NUM = 3
NUM_CLASSES = 30
SEQ_LEN = 60
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 200
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# Dataset class (keet normalization)
class HRI30SkeletonDataset(Dataset):
    def __init__(self, data_array, label_array, augment=False):
        self.data = torch.FloatTensor(data_array)
        self.labels = torch.LongTensor(label_array)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.data[idx]  # Shape: (60, 99)
        y = self.labels[idx]

        # Data normalization, reshape to (60, 33, 3)
        x_reshaped = x.view(SEQ_LEN, 33, 3)

        # Calculate center of mass (mean of all joints) for each frame
        center = torch.mean(x_reshaped, dim=1, keepdim=True)

        # Center the skeleton
        x_normalized = x_reshaped - center

        # Flatten back
        x = x_normalized.view(SEQ_LEN, 99)

        # Data augmentation
        if self.augment:
            # Add random Gaussian noise
            noise = torch.randn_like(x) * 0.01
            x = x + noise

        return x, y


# Attention module
class SelfAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(SelfAttention, self).__init__()
        self.hidden_dim = hidden_dim

        # Attention weights layer: Maps LSTM output to a weight score
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, encoder_outputs):
        # encoder_outputs shape: [Batch, Seq_Len, Hidden_Dim]
        # Calculate energy/score for each frame
        energy = self.projection(encoder_outputs)  # [Batch, Seq, 1]

        # Calculate weights (probability distribution over frames)
        weights = F.softmax(energy.squeeze(-1), dim=1)  # [Batch, Seq]

        # Weighted sum of encoder outputs
        # (Batch, Seq, 1) * (Batch, Seq, Hidden) -> (Batch, Hidden)
        outputs = (encoder_outputs * weights.unsqueeze(-1)).sum(dim=1)

        return outputs, weights


# LSTM
class SkeletonLSTMAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_num, output_dim):
        super(SkeletonLSTMAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.layer_num = layer_num

        # Bi-LSTM
        self.lstm = nn.LSTM(input_dim, hidden_dim, layer_num,
                            batch_first=True, bidirectional=True,
                            dropout=0.5)

        # Attention Layer (Input is hidden_dim * 2 because of Bi-LSTM)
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
        # lstm_out: [Batch, Seq, Hidden*2]
        lstm_out, _ = self.lstm(x)

        # Apply Attention Mechanism instead of Mean Pooling
        context_vector, attn_weights = self.attention(lstm_out)

        # Final Classification
        prediction = self.fc(context_vector)
        return prediction


# Training flow
def train():
    if not os.path.exists(TRAIN_DATA_PATH) or not os.path.exists(TRAIN_FILENAMES_PATH):
        print("[Error] Data files not found. Run pre-processing.py first.")
        return

    print("[Info] Loading skeleton data and filenames...")
    raw_data = np.load(TRAIN_DATA_PATH)
    video_filenames = np.load(TRAIN_FILENAMES_PATH)

    label_dict, label_to_id, _ = load_label_map(LABEL_CSV_PATH)
    encoded_labels, valid_indices = get_ordered_labels(video_filenames, label_dict, label_to_id)
    final_data = raw_data[valid_indices]

    # Split Data (80% Train, 20% Validation)
    full_indices = np.arange(len(final_data))
    train_indices_len = int(0.8 * len(full_indices))

    np.random.shuffle(full_indices)
    train_idx = full_indices[:train_indices_len]
    val_idx = full_indices[train_indices_len:]

    print(f"[Info] Training set size: {len(train_idx)}")
    print(f"[Info] Validation set size: {len(val_idx)}")

    # Create Datasets
    train_dataset = HRI30SkeletonDataset(final_data[train_idx], encoded_labels[train_idx], augment=True)
    val_dataset = HRI30SkeletonDataset(final_data[val_idx], encoded_labels[val_idx], augment=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Initialize Model with Attention
    model = SkeletonLSTMAttention(INPUT_DIM, HIDDEN_DIM, LAYER_NUM, len(label_to_id)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    # Weight decay helps regularization
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    # Learning Rate Scheduler
    scheduler = StepLR(optimizer, step_size=50, gamma=0.5)

    print(f"\n[Info] Starting training for {EPOCHS} epochs with Attention...")
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for data, target in train_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

        train_acc = 100 * correct / total
        avg_loss = total_loss / len(train_loader)

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(DEVICE), target.to(DEVICE)
                outputs = model(data)
                _, predicted = torch.max(outputs.data, 1)
                val_total += target.size(0)
                val_correct += (predicted == target).sum().item()

        val_acc = 100 * val_correct / val_total

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        print(
            f'Epoch [{epoch + 1}/{EPOCHS}] | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | LR: {current_lr:.5f}')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"  >>> New Best Model Saved! (Val Acc: {val_acc:.2f}%)")

    print(f"\n[Info] Training complete. Best Validation Accuracy: {best_val_acc:.2f}%")


if __name__ == "__main__":
    train()