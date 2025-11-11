import os
import json
import joblib
import pandas as pd
import src.module_4.constants as const


def handler_predict(event, _):
    """
    Perform inference using the saved simplified model.

    Input (event):
        - users: dict of user_id -> features

    Output:
        - statusCode
        - body: JSON with predictions per user_id
    """

    model_file = const.output_file_best_simplified_model
    if not os.path.exists(model_file):
        return {"statusCode": "400", "body": json.dumps({"error": "Model not found"})}

    model = joblib.load(model_file)

    users_dict = json.loads(event["users"])
    data_to_predict = pd.DataFrame.from_dict(users_dict, orient="index")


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

    predictions = model.predict(data_to_predict[simp_train_cols])
    pred_dict = dict(zip(data_to_predict.index, predictions.tolist()))

    return {"statusCode": "200", "body": json.dumps({"prediction": pred_dict})}