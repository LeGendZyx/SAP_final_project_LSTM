# HRI30 Action Recognition - LSTM with Attention

## 1. Project Overview

This project implements a **Bidirectional LSTM network with a
Self-Attention mechanism** to recognize human actions from the **HRI30
dataset**.

The pipeline extracts **99-dimensional skeleton features** (33 joints ×
3 coordinates) from video frames using **MediaPipe** and classifies them
into **30 action categories**.

### Key Features

-   **Feature Extraction:** MediaPipe Pose estimation
-   **Model Architecture:** 3-layer Bi-LSTM + Self-Attention mechanism
-   **Data Normalization:** Center-of-mass subtraction for translation
    invariance
-   **Performance:** Achieves around 75%~80% accuracy on the validation set

### Environment Requirements (CRITICAL)

To ensure successful reproduction, please use the specific Python version below. Newer versions (e.g., Python 3.11/3.12) may cause compatibility issues with mmcv or mediapipe dependencies.

Python Version: **3.10**

OS: Windows / Linux / macOS

------------------------------------------------------------------------

## 2. Folder Structure Requirement

To ensure the code runs correctly, please strictly maintain the
following directory structure.\
The code uses relative paths (e.g., `../Final Project dataset/`) to
locate data.

    Project_Root/
    │
    ├── Final Project dataset/          <-- [DATASET] Do not rename, put the data set here
    │   ├── train_set/                  <-- Contains original .avi training videos
    │   ├── test_set/                   <-- Contains original .avi test videos
    │   └── annotations/
    │       └── train_set_labels.csv    <-- Training labels
    │
    └── src/                            <-- [SOURCE CODE] Run scripts here
        ├── best_model.pth              <-- The pre-trained model file
        ├── predict.py                  <-- Script to generate test set results
        ├── train.py                    <-- Script to train the model
        ├── pre-processing.py           <-- Feature extraction script
        ├── utils.py                    <-- Helper functions
        ├── README.md                   <-- This file
        └── requirements.txt            <-- Dependency list

------------------------------------------------------------------------

## 3. Dependencies

Please install the required Python libraries before running the code:

``` bash
cd src
pip install -r requirements.txt
```

### Key dependencies

-   torch\
-   numpy\
-   pandas\
-   mediapipe\
-   opencv-python

------------------------------------------------------------------------

## 4. How to Run (Reproduction Steps)
**Please run all the scripts under the src directory by using**:
``` bash
cd src
```

### Step 1: Pre-processing (Feature Extraction)

The raw videos must be converted into skeleton feature files (`.npy`)
before training or inference.

#### To prepare the **Test Set** (REQUIRED for prediction):

This will generate `test_data.npy` and `test_filenames.npy` in the
current directory.

``` bash
python pre-processing.py test
```

#### (Optional) To prepare the **Training Set**:

Required only if you plan to re-train the model.

``` bash
python pre-processing.py train
```

------------------------------------------------------------------------

### Step 2: Inference / Testing (Generate Submission)

To evaluate the model on the test set using the submitted
`best_model.pth`:

1.  Make sure `test_data.npy` and `test_filenames.npy` exist (see Step
    1).
2.  Run the prediction script:

``` bash
python predict.py
```

**Output:**\
A file named `test_set_labels.csv` will be generated in the `src`
folder.\
This file follows the required format: `Filename, Label, ID`.

------------------------------------------------------------------------

### Step 3: Training (Optional)

If you wish to re-train the model from scratch:

1.  Make sure `train_data.npy` and `train_filenames.npy` exist (see Step
    1).
2.  Run the training script:

``` bash
python train.py
```

The script will train for **200 epochs** and save the best performing
model (based on validation accuracy) as `best_model.pth`.

------------------------------------------------------------------------

## 5. Model Configuration

-   **Input Dimension:** 99 (33 joints × 3 coordinates)
-   **Hidden Dimension:** 256
-   **Hidden Layers:** 3
-   **Sequence Length:** Fixed to 60 frames (padded/truncated)
-   **Batch Size:** 32
-   **Learning Rate:** 0.001 (with StepLR scheduler)
