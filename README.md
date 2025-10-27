# 🧠 Product Category Prediction (ML Project)

This project trains a **machine learning model** that automatically predicts the **product category** based on its **title** — a realistic use case for e-commerce platforms that upload thousands of new products daily.

---

## 🚀 Project Overview

### Goal
Automate product categorization using text classification on product titles.

### Dataset
File: `IMLP4_TASK_03-products.csv`

Each record contains:
- `Product ID`
- `Product Title`
- `Merchant ID`
- `Category Label` *(target)*
- `Product Code`
- `Number of Views`
- `Merchant Rating`
- `Listing Date`

### Example
| Product Title | Category Label |
|----------------|----------------|
| Apple iPhone 7 32GB | Mobile Phones |
| Bosch Serie 4 KGV39VL31G | Fridge Freezers |

---

## 🧰 Features

- Text preprocessing & cleaning  
- TF–IDF word features + numeric title features  
- Model: `LinearSVC`  
- Interactive prediction CLI  
- Modular scripts for easy retraining and testing  
- Jupyter Notebook for fast experiments  

---

## 📦 Project Structure

```
product_category_project/
├─ notebooks/
│  └─ 01_fast_training.ipynb
├─ scripts/
│  ├─ train_model.py
│  └─ predict_category.py
├─ models/
│  └─ product_category_model.pkl
├─ figures/
│  └─ confusion_matrix.png
├─ IMLP4_TASK_03-products.csv
└─ README.md
```

---

## ⚙️ Setup Instructions

### 1. Create and activate virtual environment
```bash
python3 -m venv .project-venv
source .project-venv/bin/activate        # On Windows: .project-venv\Scripts\activate
```

### 2. Install dependencies
```bash
pip install -U pip
pip install scikit-learn pandas numpy matplotlib joblib
```

---

## 🧠 Train the Model

Use the training script to load the dataset, train, evaluate, and save the model:

```bash
python scripts/train_model.py --data IMLP4_TASK_03-products.csv --out models/product_category_model.pkl
```

✅ The script:
- Cleans data and removes invalid rows  
- Trains a `LinearSVC` model  
- Prints evaluation metrics (accuracy, precision, recall, F1)  
- Saves model → `models/product_category_model.pkl`

Example output:
```
Accuracy: 0.94
Saved model to models/product_category_model.pkl
```

---

## 🔍 Test the Model (Interactive)

Run the prediction script and type product names manually:

```bash
python scripts/predict_category.py --model models/product_category_model.pkl
```

You’ll see:
```
Model loaded. Type a product title (or 'quit'):
> iphone 7 32gb gold,4,3,Apple iPhone 7 32GB
Prediction: Mobile Phones
> bosch serie 4 kgv39vl31g
Prediction: Fridges
> quit
```

---

## 📊 Notebook

You can also open the Jupyter Notebook for exploration and visualization:

```bash
jupyter notebook notebooks/01_fast_training.ipynb
```

Includes:
- Feature extraction code  
- Model training and evaluation  
- Confusion matrix visualization

---

## 🧩 Example Predictions

| Input Title | Predicted Category |
|--------------|--------------------|
| iphone 7 32gb gold | Mobile Phones |
| olympus e m10 mark iii geh use silber | Digital Cameras |
| kenwood k20mss15 solo | Microwaves |
| bosch wap28390gb 8kg 1400 spin | Washing Machines |
| bosch serie 4 kgv39vl31g | Fridges |
| smeg sbs8004po | Fridges |

---

## 🧾 Evaluation

The trained `LinearSVC` model achieved:

- **Accuracy:** ~94.7%  
- **Precision/Recall:** Varies slightly per category  
- **Confusion Matrix:** available in `figures/confusion_matrix.png`

---

## 🧩 Next Improvements

- Add probabilistic model (e.g. `LogisticRegression`) to get top-3 category suggestions  
- Expand feature engineering (detect brand names, units, etc.)  
- Build Flask/FastAPI endpoint for online predictions  
- Integrate with data pipeline (auto-categorization at product upload)

---

## 👨‍💻 Author
**Luka Matijašević**  
Data & Product Developer / UI Engineer  
📍 Serbia  
📧 lulemat@gmail.com

---
