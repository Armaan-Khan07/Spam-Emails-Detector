# 📧 Spam Email Detection using LSTM

A deep learning project that classifies emails as **Spam** or **Ham (Not Spam)** using an LSTM-based neural network built with TensorFlow/Keras. The model reaches **~96.7% accuracy** on a held-out test set.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Project Pipeline](#-project-pipeline)
- [Model Architecture](#-model-architecture)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Installation & Usage](#-installation--usage)
- [Tech Stack](#-tech-stack)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 🔍 Overview

Spam emails waste time and can carry phishing links or scams. This project builds an end-to-end text classification pipeline that:

1. Cleans and balances a real-world email dataset
2. Converts raw text into padded numeric sequences
3. Trains an LSTM network to distinguish spam from legitimate emails
4. Evaluates performance with accuracy/loss curves

---

## 📂 Dataset

- **File:** `datasets/spam_ham_dataset.csv`
- **Size:** 5,171 emails
- **Columns:** `label` (`ham` / `spam`), `text` (email subject + body), `label_num` (0 / 1)
- **Class imbalance:** The original data contains far more ham emails than spam, so ham was **downsampled** to match the spam count. This gives a balanced dataset and prevents the model from simply favoring the majority class.

---

## ⚙️ Project Pipeline

| Step | Description |
|------|-------------|
| 1. Data Loading | Read the CSV with Pandas and inspect class distribution |
| 2. Balancing | Downsample the ham class to equal the spam class (`random_state=42`) |
| 3. Text Cleaning | Remove the `Subject` keyword, strip punctuation, lowercase text |
| 4. Stopword Removal | Remove common English stopwords using NLTK |
| 5. Visualization | Generate WordClouds for spam and ham emails |
| 6. Tokenization | Convert text to integer sequences with the Keras `Tokenizer` |
| 7. Padding | Pad/truncate every email to a fixed length of 100 tokens |
| 8. Training | Train the LSTM model with `EarlyStopping` and `ReduceLROnPlateau` |
| 9. Evaluation | Measure test loss and accuracy, plot training curves |

---

## 🧠 Model Architecture

```
Input (100 tokens)
   ↓
Embedding (vocab_size → 32 dimensions)
   ↓
LSTM (16 units)
   ↓
Dense (32 units, ReLU)
   ↓
Dense (1 unit, Sigmoid)  →  Spam probability
```

**Training configuration**

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Loss | Binary Crossentropy |
| Batch size | 32 |
| Max epochs | 20 |
| Train/Test split | 80 / 20 |
| Callbacks | `EarlyStopping` (patience 3, monitors `val_accuracy`), `ReduceLROnPlateau` (patience 2, factor 0.5) |

---

## 📊 Results

| Metric | Score |
|--------|-------|
| **Test Accuracy** | **96.67%** |
| **Test Loss** | 0.1435 |

The training and validation accuracy curves rise together across epochs, which shows the model learns the spam patterns without severe overfitting.

---

## 🗂️ Project Structure

```
Spam-Email-Detection/
│
├── datasets/
│   └── spam_ham_dataset.csv     # Email dataset
├── spam_detection.ipynb         # Main notebook (full pipeline)
├── requirements.txt             # Python dependencies
└── README.md
```

---

## 🚀 Installation & Usage

### 1. Clone the repository

```bash
git clone https://github.com/Armaan-Khan07/Spam-Email-Detection.git
cd Spam-Email-Detection
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
```

### 3. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn nltk wordcloud scikit-learn tensorflow ipykernel
```

### 4. Run the notebook

```bash
jupyter notebook spam_detection.ipynb
```

Or open `spam_detection.ipynb` in VS Code, select the Python 3.12 kernel, and run all cells. NLTK stopwords are downloaded automatically on the first run.

---

## 🛠️ Tech Stack

- **Language:** Python 3.12
- **Deep Learning:** TensorFlow, Keras
- **NLP:** NLTK
- **Data Handling:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn, WordCloud
- **ML Utilities:** Scikit-learn
- **Environment:** Jupyter Notebook, VS Code

---

## 🔮 Future Improvements

- Add precision, recall, F1-score, and a confusion matrix for deeper evaluation
- Use a separate validation split so the test set stays untouched during training
- Try Bidirectional LSTM, GRU, or pretrained embeddings (GloVe / Word2Vec)
- Compare against classical baselines (Naive Bayes, Logistic Regression with TF-IDF)
- Fine-tune a transformer model such as DistilBERT
- Build a Streamlit web app for real-time spam prediction
- Save the model and tokenizer for deployment

---

## 👤 Author

**Armaan**
B.Tech, Artificial Intelligence & Data Science

- GitHub: [Armaan-Khan07](https://github.com/Armaan-Khan07)
- LinkedIn: [Armaan Saad](https://linkedin.com/in/armaan-saad-120251306)

---

⭐ If you found this project useful, consider giving it a star!
