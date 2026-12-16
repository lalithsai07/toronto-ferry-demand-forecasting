# Ferry Demand Forecasting Dashboard
1. Put `Toronto_Island_Ferry_Tickets.csv` next to `app.py` (or upload it in the sidebar).
2. `pip install -r requirements.txt`
3. `streamlit run app.py`

First load trains all models (about 2 min for a 3-year window); results are cached afterwards.
Files: `app.py` (UI) · `forecasting.py` (data prep, features, models, intervals, KPIs).
