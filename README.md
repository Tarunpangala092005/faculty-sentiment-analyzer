# 🎓 Faculty Feedback Opinion Mining

An NLP-powered Streamlit web application that performs sentiment analysis on student feedback to identify faculty strengths, weaknesses, and areas for improvement.

---

## 📌 Overview

This tool uses a **Multinomial Naive Bayes** classifier trained on TF-IDF features to classify student feedback into three sentiment categories — **Positive**, **Neutral**, and **Negative**. It supports both quick single-text predictions and full dataset analysis with per-faculty reports and interactive charts.

---

## ✨ Features

- **Text Input Mode** — Type or paste any feedback text and instantly get a sentiment prediction with confidence scores
- **CSV Upload Mode** — Upload a dataset of feedback records for full analysis:
  - Dataset overview with sentiment distribution charts
  - Per-faculty performance reports with strengths and weaknesses
  - Strength score by category (net sentiment)
  - Overall performance score (out of 5)
  - Actionable improvement suggestions
- **Model Performance Tab** — Confusion matrix, classification report, and all 12 notebook steps shown as collapsible code blocks

---

## 🗂️ Project Structure

```
Faculty/
├── app.py                        # Main Streamlit application
├── faculty_feedback_dataset.csv  # Sample dataset (500 records)
├── Faculty_Feedback_Simple.ipynb # Jupyter notebook (step-by-step ML walkthrough)
├── requirements.txt              # Python dependencies
└── README.md
```

---

## 📋 Dataset Format

The app expects a CSV with the following columns:

| Column | Required | Description |
|---|---|---|
| `feedback_text` | ✅ | The raw student feedback string |
| `sentiment` | ✅ | Label: `positive`, `neutral`, or `negative` |
| `faculty_name` | ✅ | Name of the faculty member |
| `feedback_category` | Optional | e.g. teaching, assessment, availability |
| `rating` | Optional | Numeric rating (e.g. 1.0–5.0) |
| `department` | Optional | Faculty's department |

The included `faculty_feedback_dataset.csv` has 500 records across 10 faculty members and 7 feedback categories (teaching, communication, assessment, availability, behavior, motivation, professionalism).

---

## 🚀 Getting Started

### 1. Clone / download the project

```bash
git clone <your-repo-url>
cd Faculty
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 🧰 Requirements

```
streamlit>=1.32.0
pandas>=1.5.0
numpy>=1.24.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
seaborn>=0.12.0
plotly>=5.14.0
```

Install all with:

```bash
pip install -r requirements.txt
```

---

## 🤖 How the ML Pipeline Works

1. **Text Cleaning** — Lowercasing and punctuation removal
2. **TF-IDF Vectorization** — Top 500 features
3. **Train/Test Split** — 80/20 split with `random_state=42`
4. **Model** — Multinomial Naive Bayes
5. **Evaluation** — Accuracy, F1-score per class, confusion matrix

The model is trained live on each uploaded dataset using `@st.cache_resource` to avoid retraining on every interaction.

---

## 📊 App Walkthrough

### Sidebar
Select between **Text Input** and **CSV Upload** modes.

### Mode 1 — Text Input
Enter feedback manually or choose from sample phrases. The app predicts sentiment and shows a horizontal bar chart of confidence probabilities for all three classes.

### Mode 2 — CSV Upload (3 tabs)

**Tab 1 — Dataset Overview**
- Sentiment counts (positive / negative / neutral / model accuracy)
- Donut chart of overall sentiment distribution
- Grouped bar chart of sentiment by feedback category
- Color-coded data table preview (top 50 rows)

**Tab 2 — Faculty Analysis**
- Select any faculty member from a dropdown
- View their sentiment breakdown, category-level charts, and a net strength score chart
- Performance report with top strengths, top weaknesses, and tailored improvement suggestions
- Overall performance score out of 5 with a verdict badge

**Tab 3 — Model Performance**
- Accuracy and per-class F1-score metric cards
- Confusion matrix heatmap
- Full classification report table
- All 12 notebook steps shown as expandable code blocks for reference

---

## 📓 Jupyter Notebook

`Faculty_Feedback_Simple.ipynb` walks through the same ML pipeline step by step — from importing libraries to training the model and generating a strengths/weaknesses report — suitable for academic submission or learning purposes.

---

## 🙌 Built With

- [Streamlit](https://streamlit.io/) — UI framework
- [Scikit-learn](https://scikit-learn.org/) — ML model and evaluation
- [Plotly](https://plotly.com/python/) — Interactive charts
- [Pandas](https://pandas.pydata.org/) — Data manipulation
- [Seaborn](https://seaborn.pydata.org/) / [Matplotlib](https://matplotlib.org/) — Static plots
