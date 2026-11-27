# Y-Knot Fraud Detective

**🔗 Live app:** https://y-knot.streamlit.app/

End-to-end credit card fraud detection built with XGBoost and a Streamlit dashboard. It handles severe class imbalance (about 0.17% of transactions are fraud) and supports batch predictions with downloadable results.

## Features

- Exploratory class-distribution chart
- XGBoost classifier with class-imbalance weighting (`scale_pos_weight`)
- Batch fraud prediction from an uploaded CSV, with probability scores and CSV download
- Performance page showing ROC-AUC, precision, recall, F1, and a confusion matrix on a held-out test set

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · Streamlit · Matplotlib · Seaborn

## Dataset

Credit Card Fraud Detection dataset from Kaggle (284,807 transactions, 492 fraud cases):
[Download creditcard.csv](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The file is about 150 MB and is **not** stored in this repository.

## Run locally

Run every command from the `Y-Knot` project folder.

```bash
git clone https://github.com/MYSTICOP221/Y-Knot.git
cd Y-Knot
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt     # Windows
# .venv/bin/python -m pip install -r requirements.txt          # macOS / Linux
```

1. Download `creditcard.csv` from Kaggle and place it in a `data/` folder:

   ```
   Y-Knot/
   └── data/
       └── creditcard.csv
   ```

2. Train the model. This writes the model, scaler, chart, and summary stats to `models/` and `images/`:

   ```bash
   .venv\Scripts\python.exe train_model.py       # Windows
   # .venv/bin/python train_model.py             # macOS / Linux
   ```

3. Start the dashboard:

   ```bash
   .venv\Scripts\python.exe -m streamlit run streamlit_app.py
   ```

   Then open http://localhost:8501.

## Project structure

```text
Y-Knot/
├── data/                    # creditcard.csv (local only, never committed)
├── models/                  # fraud_model.pkl, scaler.pkl, stats.json (committed)
├── images/                  # class_distribution.png (committed)
├── train_model.py           # Training, evaluation, and saving outputs
├── streamlit_app.py         # Streamlit dashboard
├── requirements.txt
├── .gitignore
└── README.md
```

## Using the dashboard

- **Home:** dataset size, fraud count, and fraud rate.
- **Predict Transactions:** upload a CSV with `Time`, `V1` to `V28`, and `Amount`, in that order. An optional `Class` column is ignored. The app adds `Fraud_Predicted` (1 or 0) and `Fraud_Probability` (0 to 100) to each row.
- **Performance:** test-set metrics from the last training run.
- **About:** project summary.

## Results

Fill this in from `models/stats.json` after you train on the real dataset:

| Metric | Value |
|---|---|
| ROC-AUC | _from stats.json_ |
| Precision | _from stats.json_ |
| Recall | _from stats.json_ |
| F1 score | _from stats.json_ |

Precision and recall matter more than accuracy here. A model that labels every transaction as legitimate would still be about 99.8% accurate and catch no fraud.

## Deploy to Streamlit Community Cloud

The hosted app cannot read `data/creditcard.csv`, so it runs from the committed files in `models/` and `images/`. Commit those after training:

```bash
git add models images
git commit -m "Add trained model, stats, and chart"
git push
```

Then at share.streamlit.io, create an app with:

| Setting | Value |
|---|---|
| Repository | `MYSTICOP221/Y-Knot` |
| Branch | `main` |
| Main file path | `streamlit_app.py` |

If the hosted app says "Model files are missing," the `models/` folder was not pushed. Check that `models/fraud_model.pkl` and `models/scaler.pkl` appear on GitHub.

## License

MIT. See [LICENSE](LICENSE).
