# House Price Prediction with Machine Learning Ensemble

A complete **GitHub-ready machine learning project** for predicting house sale prices using the Kaggle **House Prices: Advanced Regression Techniques** dataset.

This project:
- downloads data from Kaggle,
- preprocesses numeric and categorical features,
- trains multiple regression models,
- evaluates them with cross-validation,
- builds an **ensemble model**,
- saves the trained pipeline,
- and generates a Kaggle-ready `submission.csv`.

## Dataset
This project uses Kaggle's **House Prices: Advanced Regression Techniques** competition dataset. Kaggle describes it as a house-price prediction problem using **79 explanatory variables** for residential homes in **Ames, Iowa**. The competition provides `train.csv`, `test.csv`, and `data_description.txt`.

Competition page:
- Kaggle: House Prices - Advanced Regression Techniques

## Project Structure

```bash
house_price_prediction_project/
│
├── data/
│   └── .gitkeep
├── models/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── features.py
│   ├── train.py
│   └── predict.py
├── .gitignore
├── main.py
├── requirements.txt
└── README.md
```

## Models Used

The project trains these models:
- Random Forest Regressor
- Gradient Boosting Regressor
- Extra Trees Regressor
- XGBoost Regressor
- Voting Regressor ensemble

## Evaluation Metric

The Kaggle competition is commonly approached with a log-transformed target because house prices are right-skewed and leaderboard evaluation is based on logarithmic error. This project trains on `log1p(SalePrice)` and reports **cross-validated RMSE on the log target**, which aligns well with the competition setup.

## Features of This Project

- End-to-end regression pipeline
- Automatic missing value handling
- One-hot encoding for categorical columns
- Standard scaling for numeric columns
- Log-transformed target
- Cross-validation for fair comparison
- Ensemble prediction for stronger performance
- Model persistence with `joblib`
- Kaggle-ready submission file
- Clean folder structure for GitHub upload

## How to Run

### 1. Clone or download this project

```bash
git clone <your-repo-url>
cd house_price_prediction_project
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Kaggle API

You need to:
- create/download your Kaggle API credentials,
- place `kaggle.json` in the correct location,
- and accept the competition rules on Kaggle before downloading competition files.

Typical setup:

```bash
mkdir -p ~/.kaggle
mv kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

On Windows, place `kaggle.json` at:

```text
C:\Users\<YourUsername>\.kaggle\kaggle.json
```

### 4. Run the full pipeline

```bash
python main.py
```

This will:
1. download the dataset from Kaggle,
2. train all models,
3. compare validation scores,
4. fit the ensemble,
5. save the trained model,
6. generate `outputs/submission.csv`.

## Output Files

After running, you will get:
- `models/best_model.joblib`
- `outputs/model_scores.csv`
- `outputs/submission.csv`

## Example Git Commands

```bash
git init
git add .
git commit -m "Initial commit - House Price Prediction ML Ensemble"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

## Notes

- The Kaggle dataset itself is **not committed** to GitHub.
- This keeps the repository lightweight and reproducible.
- After download, the files stay inside `data/` locally.

## Recommended Repository Name

```text
house-price-prediction-ensemble
```

## Author

Created as a complete GitHub-ready machine learning project for house price prediction.
