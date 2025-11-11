import boto3
import pickle
import os as os
import pandas as pd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.inspection import permutation_importance
import src.module_4.constants as const


def download_data(
    id: str, key: str, prefix: str, bucket_name: str, output_dir: str
) -> list:
    # Crear la carpeta destino si no existe
    os.makedirs(output_dir, exist_ok=True)

    # Pedimos los datos a el servidor
    s3 = boto3.client("s3", aws_access_key_id=id, aws_secret_access_key=key)
    response = s3.list_objects_v2(Bucket=bucket_name, Prefix=prefix)

    downloaded_files = []

    # creamos el path de cada una de las tablas a la carpeta data/module_2_1
    for obj in response.get("Contents", []):
        key = obj["Key"]
        filename = os.path.join(output_dir, os.path.basename(key))

        s3.download_file(bucket_name, key, filename)
        print(f"Descargado: {filename}")
        downloaded_files.append(filename)


def get_data(output_dir: str) -> dict:
    datasets = {}

    for filename in os.listdir(output_dir):
        if filename.endswith(".csv"):
            path = os.path.join(output_dir, filename)
            name = os.path.splitext(filename)[0]
            datasets[name] = pd.read_csv(path)

    return datasets


def prepare_data_sets(data: pd.DataFrame) -> dict:
    """This function returns 3 data sets that follow the next rules
    - the dictonaty conaints traingin, validation and test
    - in every data set, the orders have at list 5 items
    - we usa date partition so we don't cause info leak
    """
    const.datasets_names_values
    const.datasets_min_prod

    # we filter the amount of products
    data_more_than_x = (
        data.groupby("order_id")["outcome"].sum().reset_index(name="out_sum")
    )

    data_more_than_x = data_more_than_x[
        data_more_than_x["out_sum"] >= const.datasets_min_prod
    ]
    data_formated = data[data["order_id"].isin(data_more_than_x["order_id"])]

    # we now calculate the number of elements in the 3 different data sets

    number_orders = len(data_formated)
    number_of_rows = {}

    names = list(const.datasets_names_values.keys())
    values = list(const.datasets_names_values.values())

    total_assigned = 0
    for i in range(len(values) - 1):
        count = round(values[i] * number_orders)
        number_of_rows[names[i]] = count
        total_assigned += count

    number_of_rows[names[-1]] = number_orders - total_assigned

    # we now input the 3 elements in the dataset

    data_formated["order_date"] = pd.to_datetime(data_formated["order_date"])
    data_sorted = data_formated.sort_values(
        by=["order_date", "order_id"], ascending=[True, True]
    )
    data_sorted = data_sorted.reset_index(drop=True)

    ret = {}
    base = 0
    for name, count in number_of_rows.items():
        ret[name] = data_sorted.iloc[base : base + count].copy()
        base += count

    return ret


def feature_split(df: pd.DataFrame, label_col: str) -> tuple[pd.DataFrame, pd.Series]:
    features = df.drop(label_col, axis=1)
    label = df[label_col]

    return (features, label)


def baseline(
    df: pd.DataFrame,
    input_column: str = "global_popularity",
    output_column: str = "outcome",
) -> tuple[pd.Series, pd.Series]:
    """
    Function return the baseline
    - Predicted
    - Actual results
    """
    return (df[input_column], df[output_column])


def save_results(results:dict, filename:str) -> None:
    """Guarda los resultados en un archivo local .pkl."""
    with open(filename, "wb") as f:
        pickle.dump(results, f)
    print(f"Resultados guardados en {os.path.abspath(filename)}")


def plot_ROC_PR_general(results_general: dict):
   
    colors = [
        "blue","green","red","orange","purple","brown","cyan","magenta","yellow",
        "black","pink","lime","teal","navy","maroon","gold","violet","coral",
        "olive","turquoise","crimson","khaki","orchid","plum","salmon","skyblue",
        "darkgreen",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    ax_roc, ax_pr = axes
    color_idx = 0

    best_auc = -1
    best_model = None

    for model_name, model_dict in results_general.items():
        for params, (y_pred, y_true) in model_dict.items():
            color = colors[color_idx % len(colors)]
            color_idx += 1

            label_suffix = f"{model_name} " + ", ".join(str(p) for p in params) if isinstance(params, tuple) else f"{model_name} {params}"

            # ==== ROC ====
            fpr, tpr, _ = roc_curve(y_true, y_pred)
            roc_auc = auc(fpr, tpr)
            ax_roc.plot(fpr, tpr, color=color, lw=2, label=f"{label_suffix} (AUC={roc_auc:.2f})")

            # ==== Precision-Recall ====
            precision, recall, _ = precision_recall_curve(y_true, y_pred)
            pr_auc = auc(recall, precision)
            ax_pr.plot(recall, precision, color=color, lw=2, label=f"{label_suffix} (AUC={pr_auc:.2f})")


    # ==== Formato ROC ====
    ax_roc.plot([0, 1], [0, 1], color="grey", linestyle="--")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve")
    ax_roc.legend(loc="lower right", fontsize=8)
    ax_roc.grid(True)

    # ==== Formato PR ====
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curve")
    ax_pr.legend(loc="lower left", fontsize=8)
    ax_pr.grid(True)

    plt.tight_layout()
    plt.show()


def compute_best_model_structured(results_general: dict):

    best_key = None
    best_pair = None
    best_roc_auc = -1
    best_pr_auc = -1

    for model_name, model_dict in results_general.items():
        for params, (y_pred, y_true) in model_dict.items():

            # ======== ROC (restricted to FPR ≤ 0.3) ========
            fpr, tpr, _ = roc_curve(y_true, y_pred)

            mask = fpr <= 0.3
            fpr_trunc = fpr[mask]
            tpr_trunc = tpr[mask]

            if fpr_trunc[-1] < 0.3:
                tpr_03 = np.interp(0.3, fpr, tpr)
                fpr_trunc = np.append(fpr_trunc, 0.3)
                tpr_trunc = np.append(tpr_trunc, tpr_03)

            roc_auc_trunc = auc(fpr_trunc, tpr_trunc)

            # ======== PR AUC (full curve) ========
            precision, recall, _ = precision_recall_curve(y_true, y_pred)
            pr_auc = auc(recall, precision)


            if (roc_auc_trunc > best_roc_auc) or \
               (roc_auc_trunc == best_roc_auc and pr_auc > best_pr_auc):

                best_roc_auc = roc_auc_trunc
                best_pr_auc = pr_auc
                best_key = params                
                best_pair = (y_pred, y_true)     


    return {best_key: best_pair}


def plot_permutation_importance(model, X, y, feature_names, n_repeats=20):
    """
    Computes and plots permutation importance for any Sklearn model or pipeline.
    """
    result = permutation_importance(
        model, X, y,
        n_repeats=n_repeats,
        random_state=42
    )
    
    importance = result.importances_mean
    std = result.importances_std

    idx = np.argsort(importance)

    plt.figure(figsize=(10, 8))
    plt.barh(np.array(feature_names)[idx], importance[idx], xerr=std[idx])
    plt.xlabel("Permutation Importance (Decrease in Model Score)")
    plt.title("Feature Importance via Permutation")
    plt.tight_layout()
    plt.show()
