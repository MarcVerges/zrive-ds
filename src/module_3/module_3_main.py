import src.module_3.module_3_functions as func
import src.module_3.module_3_constants as const
import pandas as pd
import os


def main():
    # 1. --- We generate the menu of the hypotesis we want to check ---

    print(
        """
    Select the task(s) you want to perform:
    - 1. General data info
    - 2. Data Processing
    """
    )

    choices = input("Enter the numbers separated by spaces: ")
    tasks = [int(x) for x in choices.split()]
    print(f"You selected: {tasks}")

    # 2. --- We check if the data is downloaded, if no, we do it ---

    files = [f for f in os.listdir(const.output_dir) if not f.endswith(".md")]

    if not os.path.exists(const.output_dir) or len(files) == 0:
        func.download_data(
            const.user_key_id,
            const.user_key_pass,
            const.prefix,
            const.bucket_name,
            const.output_dir,
        )

    datasets = func.get_data(const.output_dir)
    feture_frame = datasets["feature_frame"]

    # 3. --- We generate the basic info of the cols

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

    # 4. --- We make a basic information report of the data

    if 1 in tasks:
        result_sanity = func.sanity_check(feture_frame)
        func.show_data_quality(result_sanity, feture_frame, 1, const.report_dir)

    # 5. --- We do the actual task

    if 2 in tasks:

        # We prepare the 3 datasets
        segmented_datasets = {}
        segmented_datasets = func.prepare_data_sets(feture_frame)

        train_df = segmented_datasets["train"]
        val_df = segmented_datasets["valid"]
        test_df = segmented_datasets["test"]

        # We create the baseline for comparison using global popularity
        results_general = {}
        baseline_results = {1: (val_df["global_popularity"], val_df[label_col])}
        results_general["baseline"] = baseline_results

        # We separete the features from the objective variable
        x_train, y_train = func.feature_split(train_df, label_col)
        x_val, y_val = func.feature_split(val_df, label_col)
        x_test, y_test = func.feature_split(test_df, label_col)
        train_cols = numerical_cols + binary_cols

        # Train and validate Ridge with val_df
        ridge_results = func.Ridge(
            x_train, y_train, x_val, y_val, const.alphas, train_cols
        )
        results_general["ridge"] = ridge_results

        # Train Lasso and validate with val_df
        lasso_results = func.Lasso(
            x_train, y_train, x_val, y_val, const.alphas, train_cols
        )
        results_general["lasso"] = lasso_results

        # Unite all the results to plot them and get the best one
        best_combinations = func.plot_ROC_PR(results_general)

        # We see the varaible usage in the best Lasso and Ridge
        # (function copied from Guille)
        coef_l2, coef_l1 = func.var_imp(x_train, y_train, best_combinations, train_cols)
        func.plot_coeff_imp(coef_l2, coef_l1)

        # Since lasso only uses 3 main variables we will choose lasso
        # as our final algorithm cause its easier to mantain retrain
        # it with the validation set and test with the test set, and finally
        # comapre it with the baseline

        results_final = {}
        baseline_final = {1: (val_df["global_popularity"], val_df[label_col])}
        results_final["baseline"] = baseline_final

        train_cols_optim = ["ordered_before", "global_popularity", "abandoned_before"]
        alpha = best_combinations["lasso"]["alpha"]
        alphas = [alpha]

        x_train_val = pd.concat([x_train, x_val], axis=0)
        x_train_val = x_train_val[
            ["ordered_before", "global_popularity", "abandoned_before"]
        ]
        y_train_val = pd.concat([y_train, y_val], axis=0)

        lasso_final = func.Lasso(
            x_train_val, y_train_val, x_test, y_test, alphas, train_cols_optim
        )
        results_final["lasso"] = lasso_final

        func.plot_ROC_PR(results_final)

        print(x_train_val.shape)
        print(len(y_train_val))



if __name__ == "__main__":
    main()
