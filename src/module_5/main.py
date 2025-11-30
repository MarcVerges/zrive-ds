import pandas as pd
import os
import re
import numpy as np
import matplotlib.pyplot as plt
import lightgbm as lgb
from plotnine import ggplot, geom_histogram, aes, geom_col, coord_flip,geom_bar,scale_x_discrete, geom_point, theme,element_text,geom_boxplot

from src.module_5.constants import technical_features,n_trees,minimum_number_of_tickers,n_train_quarters,top_n,file_data_dir,plot_data_dir_save
import src.module_5.utils as utils
import src.module_5.model as mod
import src.module_5.parse_results as parse

def main():

    # 1. == We load the data set and remove quarters that have less than minimu tickets ==

    data_set = utils.load_data_feather(file_data_dir)
    df_quarter_lengths = data_set.groupby(["execution_date"]).size().reset_index().rename(columns = {0:"count"})
    data_set = pd.merge(data_set, df_quarter_lengths, on = ["execution_date"])
    data_set = data_set[data_set["count"]>=minimum_number_of_tickers]
    print(data_set.shape)


    # 2. == We generate the target ==

    data_set["diff_ch_sp500"] = data_set["stock_change_div_365"] - data_set["sp500_change_365"]

    data_set.loc[data_set["diff_ch_sp500"]>0,"target"] = 1
    data_set.loc[data_set["diff_ch_sp500"]<0,"target"] = 0

    print(data_set["target"].value_counts())


    # 3. == We run de model for a defined date ==

    execution_dates = np.sort( data_set['execution_date'].unique() )

    all_results = {}
    all_predicted_tickers_list = []
    all_models = {}

    for execution_date in execution_dates:
        print(execution_date)
        all_results,all_predicted_tickers_list,all_models,model,X_train,X_test = mod.run_model_for_execution_date(data_set,execution_date,all_results,all_predicted_tickers_list,all_models,n_trees,n_train_quarters,False)
    
    all_predicted_tickers = pd.concat(all_predicted_tickers_list)


    # 4. == We parse the results ==.

    test_results = parse.parse_results_into_df("valid_0",all_results)
    train_results = parse.parse_results_into_df("training",all_results)

    test_results_final_tree = test_results.sort_values(["execution_date","n_trees"]).drop_duplicates("execution_date",keep = "last")
    train_results_final_tree = train_results.sort_values(["execution_date","n_trees"]).drop_duplicates("execution_date",keep = "last")

    plot1 = (ggplot(test_results_final_tree) + geom_point(aes(x = "execution_date", y = "weighted-return")) + theme(axis_text_x = element_text(angle = 90, vjust = 0.5, hjust=1)))
    plot1.save(os.path.join(plot_data_dir_save, "plot_1.png"), width=10, height=5, dpi=120)
    
    plot2 = (ggplot(train_results_final_tree) + geom_point(aes(x = "execution_date", y = "weighted-return")) + theme(axis_text_x = element_text(angle = 90, vjust = 0.5, hjust=1)))
    plot2.save(os.path.join(plot_data_dir_save, "plot_2.png"), width=10, height=5, dpi=120)


    # 5. == We generate the baseline for comaprison of the proferomance between SP500 and our model

    test_results_final_tree = utils.merge_against_benchmark(test_results_final_tree, all_predicted_tickers)

    plot3 = (ggplot(test_results_final_tree[test_results_final_tree["weighted-return"]<2], aes(x = "execution_date")) + geom_point(aes(y = "weighted-return")) + geom_point(aes(y = "diff_ch_sp500_baseline"),color = "blue"))
    plot3.save(os.path.join(plot_data_dir_save, "plot_3.png"), width=10, height=5, dpi=120)


    # 6. == As we see in plot_3 we have periods where we prefom much better than the SP500 so we study those cases

    better = 0
    total = 0

    for row in range(len(test_results_final_tree)):
        if (test_results_final_tree.iloc[row]['diff_ch_sp500_baseline'] < test_results_final_tree.iloc[row]["weighted-return"]):
            better += 1
        total += 1

    print(better/total)

    print(test_results_final_tree["weighted-return"].mean())


    # 7. == As we see, we have a much higher prefomance than SP500 so we study if the model is learning

    test_lc = utils.return_learning_curve("valid_0",all_results)
    train_lc = utils.return_learning_curve("training",all_results)

    train_lc["n_trees_cat"] = pd.Categorical(train_lc["n_trees"], categories=sorted(train_lc["n_trees"].unique()))
    test_lc["n_trees_cat"] = pd.Categorical(test_lc["n_trees"], categories=sorted(test_lc["n_trees"].unique()))

    plot4 = (ggplot(train_lc, aes(x = "n_trees_cat", y = "norm_binary_logloss")) + geom_boxplot())
    plot4.save(os.path.join(plot_data_dir_save, "plot_4.png"), width=10, height=5, dpi=120)

    plot5 = (ggplot(test_lc, aes(x = "n_trees_cat", y = "norm_binary_logloss")) + geom_boxplot())
    plot5.save(os.path.join(plot_data_dir_save, "plot_5.png"), width=10, height=5, dpi=120)


    # 8. == We see that adding trees works well in train but it doesen't in test so we might be facing overfitting

    all_results_2 = {}
    all_predicted_tickers_list_2 = []
    all_models_2 = {}

    for execution_date in execution_dates:
        print(execution_date)
        all_results_2,all_predicted_tickers_list_2,all_models_2,model_2,X_train,X_test = mod.run_model_for_execution_date_2(data_set,execution_date,all_results,all_predicted_tickers_list,all_models,n_trees,n_train_quarters,False)
    
    all_predicted_tickers_2 = pd.concat(all_predicted_tickers_list_2)


    test_lc = utils.return_learning_curve("valid_0",all_results_2)
    train_lc = utils.return_learning_curve("training",all_results_2)

    train_lc["n_trees_cat"] = pd.Categorical(train_lc["n_trees"], categories=sorted(train_lc["n_trees"].unique()))
    test_lc["n_trees_cat"] = pd.Categorical(test_lc["n_trees"], categories=sorted(test_lc["n_trees"].unique()))

    plot6 = (ggplot(train_lc, aes(x = "n_trees_cat", y = "norm_binary_logloss")) + geom_boxplot())
    plot6.save(os.path.join(plot_data_dir_save, "plot_6.png"), width=10, height=5, dpi=120)

    plot7 = (ggplot(test_lc, aes(x = "n_trees_cat", y = "norm_binary_logloss")) + geom_boxplot())
    plot7.save(os.path.join(plot_data_dir_save, "plot_7.png"), width=10, height=5, dpi=120)


    # 9. == As we see the changes in the Hyperparameters have fixed the overfitting, now we study future importance with permutation importance

    feature_importance_df = utils.get_feature_importances_model2(
        all_models_2,
        importance_type="gain"
    )

    utils.plot_feature_importance_model2(
        feature_importance_df,
        top_k=25,
        save_path=os.path.join(plot_data_dir_save, "plot_8.png")
    )

    
    # 10. == As we can see, close 0 has a surprisingly high importance (which logically it shouldn't) so we preform a SHAP.

    df_X_shap, shap_values, feature_names = utils.compute_shap_values_model2(all_models_2)

    utils.plot_shap_summary(
        df_X_shap,
        shap_values,
        feature_names,
        save_path=os.path.join(plot_data_dir_save, "plot_9.png")
    )


    # 11. == As we see, the close 0 low values up the probability a lot, this is due to the fact that it is porducing data leak 
    # as explained in class, so we remobe all the realteed varaibles that can produce data leak
    
    data_set_clean = data_set

    all_results_clean = {}
    all_predicted_tickers_list_clean = []
    all_models_clean = {}

    execution_dates = np.sort(data_set_clean["execution_date"].unique())

    for execution_date in execution_dates:
        print("Training leakage-free model for:", execution_date)

        all_results_clean, all_predicted_tickers_list_clean, all_models_clean, \
        model_clean, X_train_clean, X_test_clean = mod.run_model_for_execution_date_3(
            technical_features,
            data_set_clean,
            execution_date,
            all_results_clean,
            all_predicted_tickers_list_clean,
            all_models_clean,
            n_trees,
            n_train_quarters,
            include_nulls_in_test=False,
        )


    all_predicted_tickers_clean = pd.concat(all_predicted_tickers_list_clean)

    feature_importance_df_clean = utils.get_feature_importances_model2(
        all_models_clean,
        importance_type="gain"
    )

    utils.plot_feature_importance_model2(
        feature_importance_df_clean,
        top_k=25,
        save_path=os.path.join(plot_data_dir_save, "plot_10.png")
    )

    test_results_clean = parse.parse_results_into_df("valid_0",all_results_clean)
    test_results_final_tree_clean = test_results_clean.sort_values(["execution_date","n_trees"]).drop_duplicates("execution_date",keep = "last")

    test_results_final_tree_clean = utils.merge_against_benchmark(test_results_final_tree_clean, all_predicted_tickers_clean)

    plot11 = (ggplot(test_results_final_tree_clean[test_results_final_tree_clean["weighted-return"]<2], aes(x = "execution_date")) + geom_point(aes(y = "weighted-return")) + geom_point(aes(y = "diff_ch_sp500_baseline"),color = "blue"))
    plot11.save(os.path.join(plot_data_dir_save, "plot_11.png"), width=10, height=5, dpi=120)



if __name__ == "__main__":
    main()