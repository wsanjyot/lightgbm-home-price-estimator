#  Indian Home Price Estimator

An end-to-end machine learning project: raw, messy property listings to a deployed web app that estimates home prices.

**[Try the live app](https://wsanjyot-lightgbm-home-price-estimator.streamlit.app/)**

## At a glance

| | |
|---|---|
| Problem | Predict the listing price of a home in India (regression) |
| Data | 187,531 raw listings, 21 columns |
| Model | LightGBM Regressor |
| Test performance | **R² 0.87**, MAE ₹20.6 lakh, RMSE ₹43.8 lakh |
| Against baseline | **62% lower MAE** on validation |
| Deployment | Streamlit Community Cloud |

**Skills shown:** data cleaning, exploratory analysis, leakage prevention, feature extraction, hyperparameter tuning, model evaluation, error analysis, deployment.

**Tools:** Python, pandas, NumPy, Matplotlib, scikit-learn, LightGBM, Streamlit, Git.

## Workflow
1. [Understanding the data](notebooks/01_understanding.ipynb)
2. [Cleaning](notebooks/02_cleaning.ipynb)
3. [Exploratory analysis](notebooks/03_eda_features.ipynb)
4. [Modelling and evaluation](notebooks/04_modeling.ipynb)

## Data
[House Price by Juhi Bhojani (Kaggle)](https://www.kaggle.com/datasets/juhibhojani/house-price). The raw data is not included in this repository.

## Challenges and how I solved them

| Challenge | Solution |
|---|---|
| Prices stored as text ("42 Lac", "1.40 Cr") | Converted to rupees |
| Areas in mixed units, some with commas | Converted to square feet |
| Floor stored as "10 out of 11", with words such as "Ground" | Split into floor number and total floors |
| BHK and parking details hidden inside text | Extracted with regular expressions |
| Two columns completely empty | Dropped them |
| 113,827 duplicate rows (64% of rows with a usable price) | Removed them, so copies could not appear in both training and test data |
| A price-per-sqft column that reveals the target | Dropped it to prevent data leakage |
| Implausible entries, such as a 3 BHK of 492,772 sqft | Filtered by price-per-sqft limits learned from training data only |

## Exploratory analysis

**Missing values.** `Plot Area` and `Dimensions` are completely empty, and several other columns are missing 35% to 58% of values.

![Missing values by column](images/missing_values.png)

**Price distribution.** Raw prices are heavily skewed, while log prices are close to bell-shaped, so I trained on log price.

![Price and log price distributions](images/price%20distributoin.png)

**Location.** Among the 15 most common locations, Gurgaon's median price is about five times Vadodara's.

![Median price by location](images/location%20vs%20price.png)

**Carpet area.** Price generally rises with area. The extreme points are likely data entry errors.

![Carpet area against price](images/carper%20area%20vs%20Price.png)

## Modelling
- **Split:** 70% training, 15% validation, 15% test.
- **Why LightGBM:** it handles missing values and categorical columns directly, and captures non-linear relationships. No scaling or one-hot encoding is needed.
- **Categories:** values seen fewer than 10 times in training, or unseen, are treated as missing. The app uses the same category lists.
- **Baseline:** median training price for each location.
- **Tuning:** randomized search with 3-fold cross-validation on training data. The chosen settings were reused after the outlier rule was improved.

Key settings: `n_estimators=600`, `learning_rate=0.05`, `num_leaves=100`, `min_child_samples=20`, `colsample_bytree=0.8`, `reg_lambda=0.1`.

## Results

| Validation | Baseline | Default LightGBM | Tuned LightGBM |
|---|---|---|---|
| MAE | ₹55.5 lakh | ₹22.5 lakh | **₹21.0 lakh** |
| RMSE | ₹1.13 crore | ₹52.1 lakh | **₹49.3 lakh** |
| R² | 0.15 | 0.82 | **0.84** |

**Final test (tuned model):** MAE ₹20.6 lakh, RMSE ₹43.8 lakh, R² 0.87. The closeness to validation scores suggests the model generalises well to similar listings.

## Error analysis
Median percentage error on validation, by price quartile:

| Low | Mid-low | Mid-high | High |
|---|---|---|---|
| 17.3% | 13.5% | 14.9% | 17.0% |

The model is most accurate for mid-range homes. Carpet area, super area, floor details and location were used most often in tree splits (split counts are not a measure of price impact).

![Feature importance](images/feature%20importance.png)

## Limitations
- Predictions estimate listing prices, not actual sale prices.
- Outlier filtering was also applied to validation and test data, so scores apply to plausible listings.
- Errors are larger at the low and high ends of the price range.

## Possible improvements
- Use permutation importance to better measure each feature's effect.
- Extract more information from listing descriptions, after removing any price mentions.
- Add locality-level location data.

## Project structure
```text
├── notebooks/          # four notebooks, in order
├── models/             # saved model and category lists
├── images/             # plots
├── app.py              # Streamlit app
└── requirements.txt
```

## Run locally
```bash
git clone https://github.com/wsanjyot/lightgbm-home-price-estimator.git
cd lightgbm-home-price-estimator
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
