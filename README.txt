CUSTOMER CHURN ANALYTICS FRONTEND

1. Put app.py, final_random_forest_model.pkl, and customer_churn_predictions.csv in one folder.
2. Open Terminal and cd into that folder.
3. Run:
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   streamlit run app.py
4. The dashboard opens in your browser at http://localhost:8501.

Alternatively, upload the .pkl and .csv files using the dashboard sidebar.
For new predictions, upload a CSV with the exact same input feature columns used to train the model.
