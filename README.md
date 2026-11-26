# Hotel Booking Cancellation Prediction

A machine-learning project that predicts whether a hotel reservation is likely to be canceled based on booking details.

## Project contents

Place the following files in the same project folder:

```text
Hotel-Cancellation-Prediction/
├── app.py
├── hotel_cancellation_model.pkl
├── hotel_bookings.csv
├── project_hotel.ipynb
├── requirements.txt
├── README.md
└── .gitattributes
```

- `app.py`: Streamlit interface for entering booking details and viewing a cancellation prediction.
- `hotel_cancellation_model.pkl`: Saved model and preprocessing artifacts required by the app.
- `hotel_bookings.csv`: Dataset used by the training notebook. The notebook code loads this exact filename.
- `project_hotel.ipynb`: Jupyter Notebook containing the data analysis, preprocessing, model training, and evaluation workflow.
- `requirements.txt`: Python dependencies.

## What the application does

The Streamlit app accepts booking information such as hotel type, lead time, arrival date, length of stay, guest details, market segment, room information, deposit type, customer type, price, and special requests.

After submission, the app prepares the input using the saved preprocessing artifacts, then displays:
- Whether the booking is predicted to be canceled or not canceled.
- The predicted cancellation probability.

## Machine-learning workflow

The supplied notebook code includes the following steps:

1. Load the hotel bookings dataset.
2. Inspect the data and remove duplicate rows.
3. Handle negative ADR values using the median of non-negative ADR values.
4. Clean categorical text values.
5. Split the data into training and test sets using a stratified split.
6. Impute missing values in selected columns.
7. Explore numerical and categorical features with visualizations.
8. Encode the country feature using training-set frequency values.
9. Encode the hotel feature and one-hot encode selected categorical columns.
10. Train a `RandomForestClassifier` with `class_weight="balanced"`.
11. Tune hyperparameters using `GridSearchCV` with 5-fold cross-validation and F1 scoring.
12. Evaluate the selected model using a classification report and confusion matrix.
13. Save the model and preprocessing artifacts to `hotel_cancellation_model.pkl`.

## Run locally

Use Python in a virtual environment if possible.

Install the dependencies:

```bash
pip install -r requirements.txt
```

Make sure `app.py` and `hotel_cancellation_model.pkl` are in the same directory. Then run:

```bash
streamlit run app.py
```

The app loads `hotel_cancellation_model.pkl` from its working directory. The saved artifact is expected to contain these keys:

- `model`
- `country_frequency`
- `hotel_encoder`
- `feature_columns`

## Large model file and Git LFS

The model file is approximately 275 MB, so it must not be committed as a regular Git file. This repository includes `.gitattributes` to track `*.pkl` files with Git LFS.

Install Git LFS, then run these commands from the project folder before committing the model file:

```bash
git lfs install
git lfs track "*.pkl"
git add .gitattributes
git add .
git commit -m "Add hotel cancellation prediction project"
```

Then connect the local repository to your GitHub repository and push it:

```bash
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace the remote URL with the URL of your own GitHub repository.

## Notes

- Keep the dataset filename as `hotel_bookings.csv` if you use the supplied notebook code unchanged.
- The Streamlit app requires the saved `hotel_cancellation_model.pkl` artifact; uploading `app.py` alone is not sufficient.
- Scikit-learn model files saved with Joblib/Pickle can be sensitive to library-version differences. If loading fails in another environment, use a compatible scikit-learn version to the one used when the model was trained.
- Do not upload passwords, API keys, private information, or data that you do not have permission to share.
- Add screenshots of the actual running application to the repository or your portfolio when available.
