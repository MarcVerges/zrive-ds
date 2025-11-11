import os
import pickle
import joblib
import pandas as pd
import src.module_4.utils as utils
import src.module_4.constants as const
import src.module_4.data_EDA as data_EDA
import src.module_4.linear_models as lin_mode
import src.module_4.non_linear_models as non_lin_mode
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor  
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def main():

    # 1. === We Load the Data ===.

    if not os.path.exists(const.output_dir):
        os.makedirs(const.output_dir)

    files = [f for f in os.listdir(const.output_dir) if not f.endswith(".md")]

    if len(files) == 0:
        utils.download_data(
            const.user_key_id,
            const.user_key_pass,
            const.prefix,
            const.bucket_name,
            const.output_dir,
        )

    datasets = utils.get_data(const.output_dir)
    feture_frame = datasets["feature_frame"]


    # 2. === We define basic future parameters ===.

    info_cols = ["variant_id", "order_id", "user_id", "created_at", "order_date"]
    label_col = "outcome"
    features_cols = [
        col for col in feture_frame.columns if col not in info_cols + [label_col]
    ]

    categorical_cols = ["product_type", "vendor"]
    binary_cols = [
        "ordered_before",
        "abandoned_before",
        "active_snoozed",
        "set_as_regular",
    ]

    numerical_cols = [
        col for col in features_cols if col not in categorical_cols + binary_cols
    ]


    # 3. === We Preform inital EDA ===.

    result_sanity = data_EDA.sanity_check(feture_frame)
    data_EDA.show_data_quality(result_sanity, feture_frame, 1, const.report_dir)


    # 4. === We segment the data to feed the ML models ===.

    segmented_datasets = {}
    segmented_datasets = utils.prepare_data_sets(feture_frame)

    train_df = segmented_datasets["train"]
    val_df = segmented_datasets["valid"]
    test_df = segmented_datasets["test"]

    x_train, y_train = utils.feature_split(train_df, label_col)
    x_val, y_val = utils.feature_split(val_df, label_col)
    x_test, y_test = utils.feature_split(test_df, label_col)
    train_cols = numerical_cols + binary_cols


    # 5. === We generate the baseline ===.

    base_pred, base_act = utils.baseline(val_df)

    # 6. === We Train with linear models ===.

    linear_res_ridge = {}
    ridge_full_path = const.output_file_ridge

    if os.path.exists(ridge_full_path):
        with open(ridge_full_path, "rb") as f:
            ridge_results = pickle.load(f)

    else:
        ridge_results = lin_mode.Ridge(
            x_train, y_train, x_val, y_val, const.alphas, train_cols
        )
        utils.save_results(ridge_results, ridge_full_path)

    linear_res_ridge["Base_Line"] = {1: (base_pred, base_act)}
    linear_res_ridge["Ridge"] = ridge_results
    utils.plot_ROC_PR_general(linear_res_ridge)

    
    linear_res_lasso = {}
    laso_full_path = const.output_file_lasso

    if os.path.exists(laso_full_path):
        with open(laso_full_path, "rb") as f:
            lasso_results = pickle.load(f)

    else:
        lasso_results = lin_mode.Lasso(
            x_train, y_train, x_val, y_val, const.alphas, train_cols
        )
        utils.save_results(lasso_results, laso_full_path)

    linear_res_lasso["Base_Line"] = {1: (base_pred, base_act)}
    linear_res_lasso["Lasso"] = lasso_results
    utils.plot_ROC_PR_general(linear_res_lasso)


    # 7. === We Train with non-linear models ===.

    non_linear_res_rf = {}
    individual_results_rf = {}
    rf_full_path = const.output_file_rf

    if os.path.exists(rf_full_path):
        with open(rf_full_path, "rb") as f:
            individual_results_rf = pickle.load(f)

    else:
        for num in const.number_of_trees_rf:
            for vari in const.varaible_at_split_rf:
                for samp in const.sample_size_tree_rf:
                    (
                        random_forest_pred,
                        random_forest_actual,
                    ) = non_lin_mode.random_forest(
                        x_train,
                        y_train,
                        x_val,
                        y_val,
                        num,
                        vari,
                        samp,
                        train_cols,
                    )
                    key = (num, vari, samp)
                    individual_results_rf[(num, vari, samp)] = (
                        random_forest_pred,
                        random_forest_actual,
                    )

        utils.save_results(individual_results_rf, rf_full_path)

    non_linear_res_rf["Base_Line"] = {1: (base_pred, base_act)}
    non_linear_res_rf["Random_Forest"] = individual_results_rf
    utils.plot_ROC_PR_general(non_linear_res_rf)


    non_linear_res_gb = {}
    individual_results_gb = {}
    gb_full_path = const.output_file_gb

    if os.path.exists(gb_full_path):
        with open(gb_full_path, "rb") as f:
            individual_results_gb = pickle.load(f)

    else:
        for num in const.number_of_trees_gb:
            for learn in const.learning_rate_gb:
                for depth in const.tree_depth_gb:
                    for regul in const.regularization_lambda_gb:
                        gb_pred, gb_val = non_lin_mode.gradient_boosting_trees(
                            x_train,
                            y_train,
                            x_val,
                            y_val,
                            num,
                            learn,
                            depth,
                            regul,
                            train_cols,
                        )

                        key = (num, learn, depth, regul)
                        individual_results_gb[key] = (gb_pred, gb_val)

        utils.save_results(individual_results_gb, gb_full_path)

    non_linear_res_gb["Base_Line"] = {1: (base_pred, base_act)}
    non_linear_res_gb["Gradient_Boosting_trees"] = individual_results_gb
    utils.plot_ROC_PR_general(non_linear_res_gb)


    # 8. === We Compare Best Preformance Models (only look at ROC <= 0.3) ===.

    res_base_line = {}
    res_base_line["Base_line"] = {1: (base_pred, base_act)}

    best_res = {}
    best_res["Base_line"] =utils.compute_best_model_structured(res_base_line)
    best_res["Rigde"] = utils.compute_best_model_structured(linear_res_ridge)
    best_res["Lasso"] = utils.compute_best_model_structured(linear_res_lasso)
    best_res["Rand_Forest"] = utils.compute_best_model_structured(non_linear_res_rf)
    best_res["Gradient_Boost"] = utils.compute_best_model_structured(non_linear_res_gb)

    utils.plot_ROC_PR_general(best_res)
   
    # 9. === We retrain the best model with more data ===.

    x_train_val = pd.concat([x_train, x_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)

    full_best_model_path = const.output_file_best_model

    if os.path.exists(full_best_model_path):
        with open(full_best_model_path, "rb") as f:
            model = joblib.load(full_best_model_path)

    else:
        print ("training best model")

        model = make_pipeline(
            StandardScaler(),
            GradientBoostingRegressor(
                n_estimators=const.best_number_of_trees_gb,
                learning_rate=const.best_learning_rate_gb,
                max_depth=const.best_tree_depth_gb,
                alpha=0.9, 
                subsample=1.0,  
                loss="squared_error",
                random_state=42,
            ),
        )
        model.fit(x_train_val[train_cols], y_train_val)
        joblib.dump(model,full_best_model_path)

        print("finished training")
    
    y_best_pred = pd.Series(model.predict(x_test[train_cols]), index=y_test.index)

    # 10. === We study future importance on the best model ===.

    utils.plot_permutation_importance(model,x_val[train_cols],y_val,train_cols)


    # 11. === We substract the less important futures and compare ===.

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


    full_best_model_simplified_path = const.output_file_best_simplified_model

    if os.path.exists(full_best_model_simplified_path):
        with open(full_best_model_simplified_path, "rb") as f:
            model = joblib.load(full_best_model_simplified_path)

    else:
        print ("training best model simp")

        model = make_pipeline(
            StandardScaler(),
            GradientBoostingRegressor(
                n_estimators=const.best_number_of_trees_gb,
                learning_rate=const.best_learning_rate_gb,
                max_depth=const.best_tree_depth_gb,
                alpha=0.9, 
                subsample=1.0,  
                loss="squared_error",
                random_state=42,
            ),
        )
        model.fit(x_train_val[simp_train_cols], y_train_val)
        joblib.dump(model,full_best_model_simplified_path)

        print("finished training simp")

    y_best_simp_pred = pd.Series(model.predict(x_test[simp_train_cols]), index=y_test.index)


    best_individual_results_gb = {}
    best_individual_results_gb_simp = {}
    final_comp = {}

    key = (const.best_number_of_trees_gb, const.best_learning_rate_gb, const.best_tree_depth_gb,const.best_regularization_lambda_gb)

    best_individual_results_gb[key] = (y_best_pred, y_test)
    best_individual_results_gb_simp[key] = (y_best_simp_pred, y_test)
    
    final_comp ["gb"] = best_individual_results_gb
    final_comp ["GB_simp"] = best_individual_results_gb_simp

    utils.plot_ROC_PR_general(final_comp)























    pass



if __name__ == "__main__":
    main()