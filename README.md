# Sri Lanka House Price Prediction

I built this app to estimate what a house might be listed for in Sri Lanka. Enter the location, number of bedrooms and bathrooms, house size, and land size to get an estimate in rupees. The model is a Random Forest, and the web app runs on FastAPI.

## Run it locally

Open PowerShell in the project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Open [the app](http://127.0.0.1:8000/) and try the form. The app loads the saved model from `models/house_price_model.pkl`. That model was trained with scikit-learn 1.9.0.

## Dataset and training

I used ikman.lk listings from [Ivantha’s Property Ads Dataset on Kaggle](https://www.kaggle.com/datasets/ivantha/sri-lanka-property-ads-dataset). The original CSV has 203,874 rows and 26 columns. I used the houses-for-sale listings for training.

The saved model is enough to try the app. To train it again, download the dataset and put `properties.csv` in the `data` folder. Then run:

```powershell
python -m src.train
python -m src.evaluate
```

Training replaces the saved model and `data/test_data.csv`. On the original test set of 9,708 listings, the model had an R² of 0.883 and an average absolute error of about Rs. 5.25 million.

## Run the tests

```powershell
python -m unittest discover -s test -v
```
