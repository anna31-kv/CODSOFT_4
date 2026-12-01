# SMS Spam Detection

## Project Overview
This project is developed as part of **CodSoft Machine Learning Internship – Task 4**. It uses Machine Learning and Natural Language Processing (NLP) techniques to classify SMS messages as either **Spam** or **Ham (Legitimate)**.

The objective is to identify unwanted or fraudulent messages and distinguish them from genuine messages.

## Dataset
- Dataset: SMS Spam Collection
- Total messages after removing duplicates: 5,169
- Ham messages: 4,516
- Spam messages: 653
- Dataset file: `spam.csv`

**Note:** The dataset is not included in this repository. Download the SMS Spam Collection dataset separately and place `spam.csv` inside the `dataset/` folder.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- TF-IDF Vectorization
- Joblib

## Project Workflow
1. **Data Loading:** Loaded and inspected the SMS dataset.
2. **Data Cleaning:** Removed unnecessary columns, duplicate records, and handled text formatting.
3. **Text Preprocessing:** Converted messages to lowercase and removed punctuation and extra whitespace.
4. **Feature Extraction:** Applied TF-IDF Vectorization to convert text messages into numerical features.
5. **Model Training:** Trained two Machine Learning models:
   - Multinomial Naive Bayes
   - Logistic Regression
6. **Model Evaluation:** Evaluated the models using accuracy, precision, recall, F1-score, and confusion matrices.
7. **Model Saving:** Saved the trained Logistic Regression model and TF-IDF vectorizer using Joblib.

# Model Performance

| Model |                  Accuracy | Spam Precision | Spam Recall | Spam F1-Score |

| Multinomial Naive Bayes | 94.78% | 1.00 | 0.59 | 0.74 |
| Logistic Regression | 96.42% | 0.99 | 0.73 | 0.84 |

**Best Performing Model:** Logistic Regression achieved the highest accuracy and better spam recall and F1-score among the two models.

# Confusion Matrix Visualizations

Confusion matrices help evaluate how accurately each model classifies messages into Spam and Ham categories.

### 1. Multinomial Naive Bayes

![Naive Bayes Confusion Matrix](results/naive_bayes_confusion_matrix.png)

### 2. Logistic Regression

![Logistic Regression Confusion Matrix](results/logistic_regression_confusion_matrix.png)

### Model Comparison

The Logistic Regression model performed better overall, achieving 96.42% accuracy and detecting more spam messages than Multinomial Naive Bayes.

# Project Structure

```text
CODSOFT_4/
├── dataset/
│   └── spam.csv
├── models/
│   ├── spam_classifier.pkl
│   └── tfidf_vectorizer.pkl
├── results/
│   ├── logistic_regression_confusion_matrix.png
│   ├── naive_bayes_confusion_matrix.png
│   └── model_comparison.csv
├── spam_detection.py
├── predict.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run the Project

# 1. Clone the Repository
```bash
git clone https://github.com/anna31-kv/CODSOFT_4.git
cd CODSOFT_4
```

# 2. Install Dependencies
```bash
pip install -r requirements.txt
```

# 3. Run the Training Script
After placing `spam.csv` inside the `dataset/` folder, run:

```bash
python spam_detection.py
```

# 4. Run the Spam Detection System
```bash
python predict.py
```

Enter an SMS message when prompted. The system will classify it as **SPAM** or **HAM**.

# Results
The Logistic Regression model achieved an accuracy of approximately **96.42%** on the test dataset. The trained model can also classify new SMS messages through the separate prediction script.

# Conclusion
This project demonstrates how Natural Language Processing and Machine Learning can be used to detect spam SMS messages. By comparing Multinomial Naive Bayes and Logistic Regression, Logistic Regression was selected as the final model based on its overall performance.

---

**Developed as part of the CodSoft Machine Learning Internship – Task 4.**