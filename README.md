# AI Cyberattack Detection using Deep Learning

A deep learning–based Network Intrusion Detection System (NIDS) that classifies
network traffic as **normal** or **attack** (or into 5 categories: normal, DoS,
Probe, R2L, U2R) using the **NSL-KDD** dataset.

## 🧠 Project Overview

Network intrusion detection is a classic cybersecurity problem: given features
extracted from network connections (duration, protocol, bytes transferred,
error rates, etc.), predict whether the connection is malicious.

This project trains a fully-connected **Deep Neural Network (DNN)** with
Keras/TensorFlow to perform this classification, and includes full
preprocessing, training, evaluation, and inference scripts.

## 📁 Project Structure

```
ai-cyberattack-detection/
├── data/                  # Place the NSL-KDD dataset files here
├── models/                # Saved model + encoders/scaler (generated after training)
├── outputs/                # Training plots + confusion matrix (generated after training)
├── preprocess.py          # Data loading, cleaning, encoding, scaling
├── model.py                # DNN architecture definition
├── train.py                # Training + evaluation script
├── predict.py               # Run predictions on new traffic data
├── requirements.txt
└── README.md
```

## 📊 Dataset

This project uses **NSL-KDD**, an improved version of the classic KDD Cup 1999
dataset, widely used as a benchmark for intrusion detection research.

1. Download `KDDTrain+.txt` and `KDDTest+.txt` from the
   [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/nsl.html)
   (also mirrored on Kaggle — search "NSL-KDD").
2. Place both files inside the `data/` folder.

Each record has 41 features (protocol type, service, flags, byte counts,
error rates, etc.) plus a label identifying the connection as normal or a
specific attack type (e.g. `neptune`, `smurf`, `satan`, `guess_passwd`).

## ⚙️ Setup

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd ai-cyberattack-detection

# 2. Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt
```

## 🚀 Usage

### Train the model (binary: normal vs attack)
```bash
python train.py --train data/KDDTrain+.txt --test data/KDDTest+.txt
```

### Train the model (multiclass: normal, dos, probe, r2l, u2r)
```bash
python train.py --train data/KDDTrain+.txt --test data/KDDTest+.txt --multiclass
```

### Predict on new data
```bash
python predict.py --input data/sample_traffic.csv --model models/final_model.keras
```

## 🏗️ Model Architecture

A feed-forward DNN:

```
Input (41 features)
 → Dense(128, relu) → BatchNorm → Dropout(0.3)
 → Dense(64, relu)  → BatchNorm → Dropout(0.3)
 → Dense(32, relu)  → Dropout(0.2)
 → Dense(1 or 5, sigmoid/softmax)
```

Trained with the Adam optimizer, early stopping, and model checkpointing.

## 📈 Evaluation

`train.py` reports **accuracy, precision, recall, and F1-score**, prints a
full classification report, and saves:
- `outputs/training_history.png` — loss/accuracy curves
- `outputs/confusion_matrix.png` — confusion matrix heatmap

## 🔮 Possible Extensions

- Swap the DNN for an LSTM/1D-CNN to capture sequential traffic patterns
- Try CICIDS2017 for more modern attack types (DDoS, botnet, infiltration)
- Add SHAP/feature-importance analysis for explainability
- Wrap the trained model in a simple Flask/FastAPI endpoint for real-time inference

## 📄 License

This project is for educational purposes.
