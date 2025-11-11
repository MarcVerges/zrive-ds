import os
import json
import joblib
import pandas as pd
from datetime import datetime
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import src.module_4.utils as utils
import src.module_4.constants as const

def load_data():
    """Load and return the train, validation, and test datasets."""
    datasets = utils.get_data(const.output_dir)
    feature_frame = datasets["feature_frame"]

    segmented_datasets = utils.prepare_data_sets(feature_frame)
    train_df = segmented_datasets["train"]
    val_df = segmented_datasets["valid"]
    test_df = segmented_datasets["test"]

    label_col = "outcome"
    x_train, y_train = utils.feature_split(train_df, label_col)
    x_val, y_val = utils.feature_split(val_df, label_col)
    x_test, y_test = utils.feature_split(test_df, label_col)

    simp_train_cols = [
        "ordered_before",
        "set_as_regular",
        "global_popularity",
        "abandoned_before",
        "std_days_to_buy_product_type",
        "avg_days_to_buy_product_type",
        "avg_days_to_buy_variant_id",
        "days_since_purchase_variant_id",
        "user_order_seq",
        "days_since_purchase_product_type",
        "normalised_price",
        "std_days_to_buy_variant_id",
    ]

    return x_train, y_train, x_val, y_val, x_test, y_test, simp_train_cols


def handler_fit(event, _):
    """
    Fit the simplified best model and save it to disk.

    Input (event):
        - model_parametrisation: dict of hyperparameters (optional, will default to const values)

    Output:
        - statusCode
        - body: JSON with model_path and model_name
    """

    params = event.get("model_parametrisation", {})
    n_estimators = params.get("n_estimators", const.best_number_of_trees_gb)
    learning_rate = params.get("learning_rate", const.best_learning_rate_gb)
    max_depth = params.get("max_depth", const.best_tree_depth_gb)

    # Load datasets
    x_train, y_train, x_val, y_val, x_test, y_test, simp_train_cols = load_data()

    # Concatenate train+val
    x_train_val = pd.concat([x_train, x_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)

    # Model name with current date
    date_str = datetime.now().strftime("%Y_%m_%d")
    model_name = f"push_{date_str}"
    model_path = os.path.join(const.output_dir, f"{model_name}.joblib")

    # Train the simplified best model
    model = make_pipeline(
        StandardScaler(),
        GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            alpha=0.9,
            subsample=1.0,
            loss="squared_error",
            random_state=42,
        ),
    )
    model.fit(x_train_val[simp_train_cols], y_train_val)

    # Save to disk
    joblib.dump(model, model_path)

    return {
        "statusCode": "200",
        "body": json.dumps({"model_name": model_name, "model_path": model_path}),
    }
