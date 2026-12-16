# 🛡️ Hate Speech Detection System

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

An end-to-end **Natural Language Processing (NLP)** application that detects and classifies hateful or abusive text in real time. Originally developed as a 12th-grade AI Capstone Project and published as a Computer Science & Engineering portfolio showcase, this project goes beyond notebook experimentation by serializing trained ML artifacts with `pickle`, embedding the Python backend into a custom **HTML/CSS web interface**, and packaging the software into a **standalone desktop application**.

---

## 📋 Table of Contents
- [Overview](#-overview)
- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Model Pipeline & Evaluation](#-model-pipeline--evaluation)
- [Limitations & Future Roadmap](#-limitations--future-roadmap)
- [Team & Acknowledgments](#-team--acknowledgments)
- [License](#-license)

---

## 🔍 Overview

Online platforms face an overwhelming volume of user-generated content, making manual moderation of hate speech and cyberbullying nearly impossible at scale. This project provides an automated, lightweight screening tool that evaluates user-inputted text on demand and classifies it into distinct safety categories:

- **Hate Speech:** Targeted, discriminatory, or dehumanizing language aimed at protected identity traits (race, religion, ethnicity, gender, nationality, disability, etc.).
- **Offensive Language:** Rude, profane, or aggressive language that does not constitute identity-based hate speech.
- **Neutral / Acceptable Speech:** Safe, non-harmful everyday communication.
<img width="959" height="509" alt="Screenshot 2026-12-16 195017" src="https://github.com/user-attachments/assets/9492de1f-283d-4ec1-a6ef-b9dfcc1611eb" />

---

## ⚙️ System Architecture

```text
┌──────────────────────┐      Button Click       ┌──────────────────────────┐
│   HTML / CSS UI      │ ──────────────────────► │     Python Backend       │
│  (Web / Laptop App)  │                         │   (Local Server / App)   │
└──────────────────────┘                         └────────────┬─────────────┘
           ▲                                                  │
           │                                                  ▼
           │                                     ┌──────────────────────────┐
           │                                     │   NLP Text Preprocessing │
           │                                     │  (Regex, NLTK, Lemmatize)│
           │                                     └────────────┬─────────────┘
           │                                                  │
           │                                                  ▼
           │                                     ┌──────────────────────────┐
           │       Classification Result         │   Pickle Model Recall    │
           └─────────────────────────────────────┤ • vectorizer.pkl (TF-IDF)│
                                                 │ • model.pkl (Classifier) │
                                                 └──────────────────────────┘
```

---

## ✨ Key Features

- **One-Click Real-Time Inference:** Triggered directly from a custom HTML/CSS frontend so users can test sentences instantaneously.
- **Fast Startup via `pickle` Serialization:** Pre-trained classifier weights and fitted TF-IDF vocabulary vectors are serialized into `.pkl` files and loaded into memory on launch—no retraining required during runtime.
- **Cross-Environment Deployment:** Runs both as a local web application (`http://127.0.0.1:5000/`) and as a packaged standalone laptop application.
- **Privacy-First Processing:** Evaluates text strictly in memory during active sessions without storing or logging user inputs.

---

## 🛠️ Tech Stack

| Category | Tools & Libraries |
| :--- | :--- |
| **Programming & Scripting** | Python 3, HTML5, CSS3, JavaScript |
| **NLP & Text Processing** | NLTK (`word_tokenize`, `stopwords`, `WordNetLemmatizer`), Regular Expressions (`re`) |
| **Machine Learning** | Scikit-Learn (`TfidfVectorizer`, `LogisticRegression`, `DecisionTreeClassifier`, `GridSearchCV`) |
| **Data Analysis & Visuals** | Pandas, NumPy, Matplotlib, Seaborn, WordCloud |
| **Model Persistence** | Python `pickle` |
| **Prototyping & IDE** | Orange Data Mining, PyCharm Community Edition |

---

## 📂 Project Structure

```text
hate-speech-detector/
├── app.py                  # Main backend script serving the UI and handling predictions
├── train_model.py          # Data cleaning, TF-IDF vectorization, model training & pickling
├── models/
│   ├── model.pkl           # Serialized trained ML classification model
│   └── vectorizer.pkl      # Serialized fitted TfidfVectorizer
├── templates/
│   └── index.html          # Frontend HTML structure
├── static/
│   └── style.css           # Frontend CSS styling
├── data/
│   └── hatespeech1.csv     # Labeled dataset for training and validation
├── docs/
│   └── Project_Logbook.pdf # Complete AI Capstone documentation & testing records
├── requirements.txt        # Python dependencies
├── .gitignore              # Git ignore rules
├── LICENSE                 # MIT License
└── README.md               # Project documentation
```
will be updated soon to same structure.

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have **Python 3.9+** and **pip** installed on your system.

### 2. Clone the Repository
```bash
git clone [https://github.com/](https://github.com/)Abhinav-M8/hate-speech-detector.git
cd hate-speech-detector
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data Assets
Run the following once in your terminal or Python shell to download the required tokenization and lemmatization corpora:
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### 5. Run the Application
Launch the Python backend to start the interface:
```bash
python app.py
```
Then open your browser and visit `http://127.0.0.1:5000/` (or launch the packaged desktop executable directly on your laptop).

*(Optional)* **Retraining the Model:** If you update the dataset in `data/` ie- labeled_data.csv and want to regenerate `model.pkl` and `vectorizer.pkl`:
```bash
python train_model.py
```

---

## 📊 Model Pipeline & Evaluation

1. **Preprocessing:** Raw tweets/sentences are converted to lowercase and cleaned of URLs, `@mentions`, `#hashtags`, punctuation, and English stop words, followed by WordNet lemmatization.
2. **Feature Engineering:** Processed text is converted into numerical feature matrices using `TfidfVectorizer` with n-gram ranges (`(1,2)` and `(1,3)`) to capture both unigrams and multi-word context.
3. **Model Selection & Tuning:** Workflows were initially prototyped visually in **Orange Data Mining** before implementing and tuning classifiers in Python using `train_test_split`, `GridSearchCV`, confusion matrices, and precision/recall/F1 metrics.

---

## 🔭 Limitations & Future Roadmap

Peer user-testing highlighted key challenges inherent to classical n-gram NLP models—particularly around **sarcasm, coded slang, memes, and context-dependent humor**. Planned future upgrades include:
- [ ] **Contextual Deep Learning:** Upgrade the classifier backbone to transformer architectures (**BERT** or **RoBERTa**) for stronger semantic and sarcasm understanding.
- [ ] **Explainable Predictions:** Display confidence percentages and highlight specific trigger tokens responsible for a flag.
- [ ] **Multilingual Support:** Expand training datasets to support Hindi, Telugu, and code-mixed Hinglish text.
- [ ] **User Feedback Loop:** Add an interface option to report false positives/negatives for iterative model improvement.

---

## 🤝 Team & Acknowledgments

- **Project Lead & Full-Stack / ML Developer:** [Abhinav Virupaksha Marvi](https://github.com/Abhinav-M8) — Architecture, Python ML pipeline, `pickle` integration, HTML/CSS web interface, and desktop app packaging.
- **Faculty Mentor:** Ms. Veena Hegde (AI Subject Teacher, Delhi Public School, Hyderabad)
- **Project Teammates:** Adhya Misra, Isha Reddy Baddam, Ruhaan Chaudhary, and Nadella Suryakumari (Research, Data Curation, User Testing, Documentation, and Presentation).

---

## 📄 License

Distributed under the **GPL3.0 License**. See [`LICENSE`](LICENSE) for more information.
