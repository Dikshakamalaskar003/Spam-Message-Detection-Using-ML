# Spam Message Detection Using Machine Learning

##  Project Overview
This project implements a **Spam Message Detection System** using **Machine Learning** techniques in Python.  
The main objective is to classify SMS messages as **Spam** or **Ham (Not Spam)**.

This project is developed **purely for understanding Machine Learning and Neural Network fundamentals** and is suitable for **academic and learning purposes**.

---

##  Academic Context
- **Student Level:** MSc (Computer Science / Data Science)
- **Purpose:** Learning and understanding text classification using ML
- **Focus:** Feature extraction, model training, and evaluation

---

##  Machine Learning Approach
The project uses the following concepts:

- **Text Preprocessing**
- **TF-IDF (Term Frequency–Inverse Document Frequency)**
- **Logistic Regression Classifier**
- **Train–Test Split**
- **Model Evaluation Metrics**

---

##  Dataset
- **File:** `spam.csv`
- **Source:** SMS Spam Collection Dataset
- **Classes:**
  - `ham` → Not Spam
  - `spam` → Spam

---

##  Technologies Used
- Python
- Pandas
- Scikit-learn

---

##  Implementation Steps
1. Load and explore the dataset
2. Convert text labels (ham/spam) into numeric form
3. Transform text messages into numerical features using **TF-IDF**
4. Split data into training and testing sets
5. Train a **Logistic Regression** model
6. Evaluate the model using:
   - Accuracy
   - Precision
   - Recall
   - F1-score

---

##  How to Run the Project

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/Spam-Message-Detection-Using-ML.git
cd Spam-Message-Detection-Using-ML
