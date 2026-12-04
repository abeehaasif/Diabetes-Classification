# Assignment: 1
## Diabetes Classification Using Scikit-learn, Git and DVC

**Submitted By:** Abeeha Asif  
**Registration Number:** 04162313012  
**Course:** MLOps  
**Instructor:** Tehreem Qasim  
**Department:** Institute of Information Technology  
**University:** Quaid-i-Azam University, Islamabad

---

## Project Files

- [**screenshots/**](screenshots/) – Evidence of dataset inspection, preprocessing, model training and DVC versioning.
- [**final_model_comparison.txt**](final_model_comparison.txt) – Detailed model evaluation results.
- [**src/**](src/) – Python scripts for data preprocessing and model training.

---

## Project Overview

A machine learning project that predicts diabetes using Scikit-learn classifiers, with Git for version control and DVC for data and model tracking.

---

## Workflow

1. Inspected the dataset: 5,000 records, 15 features and no missing values.
2. Applied an 80/20 stratified train-test split.
3. Scaled features using Min-Max Scaling.
4. Applied SMOTE to training data only.
5. Trained KNN, Decision Tree and Random Forest.
6. Evaluated models using accuracy, precision, recall and confusion matrices.
7. Saved trained models using Joblib.
8. Tracked datasets, models and results using DVC.
9. Managed project versions using Git and GitHub.

---

## Model Results

![Model Comparison](screenshots/8%20model%20comparison%20table.png)

---

## Technologies

Python, Pandas, Scikit-learn, Imbalanced-learn, Joblib, Git, GitHub and DVC.

---

## Run the Project

```bash
pip install -r requirements.txt
python src/preprocessing.py
python src/train_models.py
```

**Check DVC tracking:**

```bash
python -m dvc status
```

---

## GitHub Repository

[Diabetes Classification – Assignment 1](https://github.com/abeehaasif/Diabetes-Classification)