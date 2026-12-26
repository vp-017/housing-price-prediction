# Housing Price Prediction

Predicts house prices with multiple linear regression, using Python and scikit-learn.

## Dataset

`data/Housing.csv` has 545 houses. The target is `price`. The 12 features include area, bedrooms, bathrooms, stories, parking, air conditioning and furnishing status.

## How it works

1. One-hot encodes the yes/no and furnishing columns
2. Splits the data into 80% training and 20% test
3. Trains a linear regression model
4. Prints predicted and actual prices for the test set
5. Asks for a new house's details and predicts its price

## Results

On the 109-house test set:

| Metric | Value |
|---|---|
| R² | 0.66 |
| MAE | 716,231 |
| RMSE | 988,172 |

## Run it

```bash
git clone https://github.com/vp-017/housing-price-prediction.git
cd housing-price-prediction
pip install numpy pandas scikit-learn
cd data
python ../src/multiple_linear_regression.py
```

## Project structure

```
data/Housing.csv
src/multiple_linear_regression.py
README.md
```
