# Auto-ML Service

**Upload a table, get a model and a report.** A Streamlit app that detects the task (classification, regression or
time series), then runs EDA, preprocessing, model search and SHAP explanations, and hands back an HTML report.
No code.

[Demo video](https://youtu.be/rONjcUmTDWk)

<p align="center">
  <img src="images/image-9.png" width="720" alt="Model leaderboard ranked by validation MSE"/>
</p>

## Quickstart

```bash
git clone https://github.com/Shawn-Son/Auto-ML-Service.git && cd Auto-ML-Service
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`, upload a CSV or Parquet file, and pick the target column (plus the time column for
time series). Sample datasets for each task are in `dataset/`: Titanic and `faults.csv` for classification, Ames
Housing and body fat for regression, daily temperatures, ComEd hourly load and champagne sales for time series.

## What happens after upload

| Step | What it does |
|---|---|
| Task detection | Picks classification, regression or time series from the target and time columns |
| EDA | Distributions, missing values, outliers, trend and seasonality; large files are sampled |
| Preprocessing | Imputation, outlier handling, scaling, encoding; lag and rolling features for time series |
| Model search | Tunes and cross-validates LightGBM, XGBoost, Random Forest, Gradient Boosting, Ridge, Lasso, ElasticNet and more, then ranks them on a leaderboard |
| Explanations | SHAP and permutation importance for the best model |
| Report | One downloadable HTML report with every step above |

<details>
<summary>Screenshots</summary>

Upload and task detection

![Upload](images/image.png)

EDA

![EDA](images/image-1.png)
![EDA](images/image-2.png)
![EDA](images/image-3.png)
![EDA](images/image-4.png)
![EDA](images/image-5.png)
![EDA](images/image-6.png)
![EDA](images/image-7.png)

Preprocessing log

![Preprocessing](images/image-8.png)

SHAP and feature importance

![SHAP](images/image-10.png)
![SHAP](images/image-11.png)
![SHAP](images/image-12.png)
![SHAP](images/image-13.png)

Report download and an excerpt

![Report](images/image-14.png)
![Report](images/image-15.png)
![Report](images/image-16.png)

</details>

## Code layout

```
app.py                Streamlit UI
automl/detector.py    task detection
automl/io.py          loading CSV / Parquet
automl/{classification,regression,timeseries}/
    eda.py  preprocessing.py  model_search.py  evaluation.py  report.py
```

Each task has the same five modules, so adding a model means editing that task's `model_search.py`.

## Limits

- Tabular data only: no images, text or streaming.
- Classical models only: no deep learning or specialised time-series models (LSTM, Prophet).
- Above about 100,000 rows some EDA and search steps sample, and runs get slower.
- Built for learning and fast prototyping, not for production decisions.

MIT License.
