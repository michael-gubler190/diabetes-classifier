import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def load_data(filepath="diabetes_data.csv"):
    """
    Loads the diabetes dataset from a CSV file.
    Returns:
        X (pd.DataFrame): feature matrix
        y (pd.Series): target labels
    """
    diabetes_data = pd.read_csv(filepath)
    X = diabetes_data.drop(columns=["Outcome"])
    y = diabetes_data["Outcome"]

    glucose_mean = X["Glucose"].mean()
    blood_pressure_mean = X["BloodPressure"].mean()
    skin_thickness_mean = X["SkinThickness"].mean()
    bmi_mean = X["BMI"].mean()

    X.loc[X["Glucose"] == 0, "Glucose"] = glucose_mean
    X.loc[X["BloodPressure"] == 0, "BloodPressure"] = blood_pressure_mean
    X.loc[X["SkinThickness"] == 0, "SkinThickness"] = skin_thickness_mean
    X.loc[X["BMI"] == 0, "BMI"] = bmi_mean

    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Splits the data into training and test sets.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """
    Trains a Logistic Regression classifier.
    Returns:
        model: trained scikit-learn classifier
    """
    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)

    return model


def evaluate_model(model: LogisticRegression, X_test, y_test):
    """
    Evaluates the trained model.
    Returns:
        metrics (dict): A dictionary with keys: 
        'accuracy', 'precision', 'recall', 'f1_score'
    """
    predicted_scores = model.predict(X_test)

    accuracy = accuracy_score(y_test, predicted_scores)
    precision = precision_score(y_test, predicted_scores)
    recall = recall_score(y_test, predicted_scores)
    F1_score = f1_score(y_test, predicted_scores)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": F1_score
    }

