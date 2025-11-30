import pandas as pd
import numpy as np
from sklearn.metrics import log_loss
from plotnine import ggplot, aes, geom_col, coord_flip, theme, element_text
import shap
import matplotlib.pyplot as plt


def load_data_feather (file_dir:str) -> pd.DataFrame:
    return (pd.read_feather(file_dir))


def get_weighted_performance_of_stocks(df,metric):
    df["norm_prob"] = 1/len(df)
    return np.sum(df["norm_prob"]*df[metric])


def get_top_tickers_per_prob(preds,train_set,test_set,top_n):
    if len(preds) == len(train_set):
        data_set = train_set.copy()
    elif len(preds) == len(test_set):
        data_set = test_set.copy()
    else:
        assert ("Not matching train/test")
    
    data_set["prob"] = preds
    data_set = data_set.sort_values(["prob"], ascending = False)
    data_set = data_set.head(top_n)
    return data_set


def top_wt_performance(preds,train_set,test_set,top_n):

    top_dataset = get_top_tickers_per_prob(preds,train_set,test_set,top_n)
    return "weighted-return", get_weighted_performance_of_stocks(top_dataset,"diff_ch_sp500"), True


def merge_against_benchmark(metrics_df, all_predicted_tickers, top_n_market_cap = 500):
    all_predicted_tickers = all_predicted_tickers.sort_values(["execution_date", "Market_cap"], ascending = False)
    all_predicted_tickers["rank"] = all_predicted_tickers.groupby(["execution_date"]).cumcount()
    all_predicted_tickers_top_mc = all_predicted_tickers[all_predicted_tickers["rank"]<=500]
    baseline = all_predicted_tickers_top_mc.groupby("execution_date")["diff_ch_sp500"].mean().reset_index()
    baseline = baseline.rename(columns = {"diff_ch_sp500": "diff_ch_sp500_baseline"})
    baseline["execution_date"] = baseline["execution_date"].astype(str)
    metrics_df = pd.merge(metrics_df, baseline, on = "execution_date")
    return metrics_df


def return_learning_curve(set_,all_results):
    learning_curves = pd.DataFrame()
    learning_curve = pd.DataFrame()

    for date in all_results:
        learning_curve = pd.DataFrame(all_results[date][set_])
        learning_curve["n_trees"] = list(range(len(learning_curve)))
        learning_curve["execution_date"] = date
        learning_curves = pd.concat([learning_curves, learning_curve])

    for column in learning_curves.columns:
        if column not in ["n_trees", "execution_date"]:
            first_metric = learning_curves[[column, "execution_date"]].drop_duplicates("execution_date")
            first_metric = first_metric.rename(columns = {column: "first_" + column})
            learning_curves = pd.merge(learning_curves, first_metric, on = "execution_date")
            learning_curves["norm_" + column] = (learning_curves[column] - learning_curves["first_" + column]) / learning_curves["first_" + column]
            learning_curves = learning_curves.drop(columns = ["first_" + column])
    
    learning_curves["execution_date"] = learning_curves["execution_date"].astype(str)
    
    return learning_curves


def get_feature_importances_model2(all_models_2, importance_type: str = "gain"):

    rows = []

    for execution_date, model_info in all_models_2.items():
        model = model_info["model"]
        X_test = model_info["X_test"]

        importances = model.feature_importance(importance_type=importance_type)
        features = X_test.columns

        for feat, imp in zip(features, importances):
            rows.append({
                "execution_date": execution_date,
                "feature": feat,
                "importance": imp
            })

    df_importance = pd.DataFrame(rows)
    df_importance["mean_importance"] = df_importance.groupby("feature")["importance"].transform("mean")

    return df_importance


def plot_feature_importance_model2(df_importance, top_k: int = 25, save_path: str = None):

    df_plot = (
        df_importance.groupby("feature")["importance"]
        .mean()
        .reset_index()
        .sort_values("importance", ascending=False)
        .head(top_k)
    )

    df_plot["feature"] = pd.Categorical(
        df_plot["feature"],
        categories=df_plot.sort_values("importance")["feature"]
    )

    p = (
        ggplot(df_plot, aes(x="feature", y="importance"))
        + geom_col()
        + coord_flip()
        + theme(axis_text_y=element_text(size=8))
    )

    if save_path:
        p.save(save_path, width=10, height=8, dpi=120)

    return p


def compute_shap_values_model2(all_models_2):

    all_shap = []
    all_X = []

    for exec_date, model_info in all_models_2.items():
        model = model_info["model"]
        X_test = model_info["X_test"]

        explainer = shap.TreeExplainer(model)

        shap_vals = explainer.shap_values(X_test)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]

        all_shap.append(shap_vals)
        all_X.append(X_test)

    shap_values = np.vstack(all_shap)
    df_X = pd.concat(all_X)
    feature_names = df_X.columns.tolist()

    return df_X, shap_values, feature_names


def plot_shap_summary(df_X, shap_values, feature_names, save_path=None):
   
    plt.figure(figsize=(10, 14))
    shap.summary_plot(
        shap_values,
        df_X,
        feature_names=feature_names,
        show=False
    )

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)

    plt.close()
