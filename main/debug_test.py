from diabetes_classifier import (
    load_data,
    split_data,
    train_model,
    evaluate_model
)

# 1. Test Data Loading
try:
    X, y = load_data("diabetes_data.csv")
    print("--- Data Loading ---")
    print(f"X shape: {X.shape} (Expected: (768, 8))")
    print(f"y shape: {y.shape} (Expected: (768,))")
except Exception as e:
    print(f"Error in load_data: {e}")

# 2. Test Data Splitting
try:
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.5, random_state=42)
    print("\n--- Data Splitting ---")
    print(f"Train size: {X_train.shape[0]} (Expected: 614)")
    print(f"Test size: {X_test.shape[0]} (Expected: 154)")
except Exception as e:
    print(f"Error in split_data: {e}")

# 3. Test Model Training
try:
    model = train_model(X_train, y_train)
    print("\n--- Model Training ---")
    print(f"Model trained successfully: {model}")
except Exception as e:
    print(f"Error in train_model: {e}")

# 4. Test Model Evaluation
try:
    metrics = evaluate_model(model, X_test, y_test)
    print("\n--- Model Evaluation ---")
    if isinstance(metrics, dict):
        for metric_name, value in metrics.items():
            print(f"{metric_name.capitalize()}: {value:.4f}")
    else:
        print("Error: evaluate_model should return a dictionary.")
except Exception as e:
    print(f"Error in evaluate_model: {e}")