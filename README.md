# Concrete Compressive Strength Predictor

A small machine-learning web app that predicts the compressive strength of a
concrete mix (in MPa) from its ingredients and curing age. Built with a Random
Forest regression model and a Streamlit front end.

**[ Live app ]** — add your Streamlit Community Cloud link here once deployed.

---

## What it does

You enter a mix design — how much cement, slag, fly ash, water, superplasticizer,
coarse aggregate and fine aggregate (all in kg/m³), plus how many days the concrete
has cured — and the app predicts its compressive strength and tells you which
structural class it falls into (from non-structural fill up to ultra-high-strength
precast concrete).

Compressive strength is the standard way engineers rate concrete: it's the load
per unit area the material can take before it crushes, measured in megapascals (MPa).

## The data

I used the [UCI Concrete Compressive Strength dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)
— 1,030 real concrete samples with 8 input features and the measured strength as
the target. After removing 25 duplicate rows I trained on 753 mixes and held out
252 for testing.

## The model

A Random Forest Regressor (100 trees). The features are standardised with a
`StandardScaler` before prediction, and both the scaler and the model are saved
together in `concrete_project_rf.pkl`.

Performance on the held-out test set:

| Metric | Value |
|---|---|
| R² | 0.884 |
| Mean absolute error | ±3.75 MPa |
| RMSE | 5.69 MPa |

In plain terms: the model explains about 88% of the variation in strength, and a
typical prediction is within roughly 3.75 MPa of the true value.

## Files

| File | What it is |
|---|---|
| `concrete_data.ipynb` | The full notebook — EDA, preprocessing, training and evaluation |
| `concrete_project_rf.pkl` | The trained model + scaler, saved together |
| `concrete_data.csv` | The dataset |
| `app.py` | The Streamlit web app |
| `requirements.txt` | Dependencies |

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

## Deploy on Streamlit Community Cloud

1. Push this folder to a public GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect the repo, and
   point it at `app.py`.
3. `requirements.txt` pins scikit-learn to the version the model was saved with,
   so the pickle loads cleanly with no version warnings.
