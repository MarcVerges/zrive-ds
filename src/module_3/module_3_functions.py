import boto3
import os as os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import src.module_3.module_3_constants as const
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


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


def general_check(dataset: pd.DataFrame) -> list:
   
    """Return basic info about the dataset."""
    if dataset.empty:
        return [True]
    rows, columns = dataset.shape
    return [False, rows, columns, str(type(dataset))]


def type_NaN_data(dataset: pd.DataFrame) -> list[dict]:
   
    """Return [ {column: dtype}, {column: NaN_count} ]"""
    return [dataset.dtypes.astype(str).to_dict(), dataset.isna().sum().to_dict()]


def duplicate_columns(dataset: pd.DataFrame, sample: int = 1000) -> list[tuple]:
    
    """
    Return list of duplicate numeric columns.
    Uses a small random sample for large datasets to speed up comparison.
    """
    dup_cols = []
    numeric_cols = [
        col for col in dataset.columns if pd.api.types.is_numeric_dtype(dataset[col])
    ]

    # If dataset is very large, sample to avoid huge comparisons
    if len(dataset) > sample:
        data_to_check = dataset[numeric_cols].sample(sample, random_state=0)
    else:
        data_to_check = dataset[numeric_cols]

    # Hashing approach to detect duplicates fast
    col_hashes = data_to_check.apply(
        lambda s: pd.util.hash_pandas_object(s, index=False).sum()
    )
    duplicates = col_hashes[col_hashes.duplicated(keep=False)]

    if not duplicates.empty:
        hash_groups = duplicates.groupby(duplicates).groups
        for group in hash_groups.values():
            cols = list(group)
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    dup_cols.append((cols[i], cols[j]))

    return dup_cols or [("no_match", "no_match")]


def calculation_min_max_str(dataset: pd.DataFrame) -> dict:
   
    """Vectorized min, max, mean per column."""

    ret = {}
    numeric_cols = dataset.select_dtypes(include=[np.number])
    date_cols = dataset.select_dtypes(include=["datetime64[ns]", "datetime64[ns, UTC]"])

    # Numeric stats
    for col in numeric_cols:
        s = numeric_cols[col]
        ret[col] = [s.max(), s.min(), s.mean()]

    # Date stats
    for col in date_cols:
        s = date_cols[col]
        ret[col] = [s.max(), s.min(), "n/a"]

    # Non-numeric / non-date
    for col in dataset.columns:
        if col not in ret:
            ret[col] = ["not_numerical"] * 3

    return ret


def sanity_check(dataset: pd.DataFrame, name: str = "dataset") -> dict:
   
    """Run all checks efficiently on a single DataFrame."""
    list_res = general_check(dataset)

    if not list_res[0]:
        type_nan = type_NaN_data(dataset)
        dup = duplicate_columns(dataset)
        stats = calculation_min_max_str(dataset)

        list_res.extend(type_nan)
        list_res.append(dup)
        list_res.append(stats)

    return {name: list_res}


def show_data_quality(
    data_quality: dict, dataset: pd.DataFrame, number: int, dir: str
) -> None:
   
    """Generate Markdown report for a single dataset."""
    output_file = f"{dir}{number}.md"

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# Data Quality Report\n\n")

        for name, data in data_quality.items():
            f.write(f"## Dataset: {name}\n")
            f.write(f"{'-' * (9 + len(name))}\n\n")

            f.write("### General check\n")
            f.write(f"- Empty: {data[0]}\n")
            if not data[0]:
                f.write(f"- Rows: {data[1]}\n")
                f.write(f"- Columns: {data[2]}\n")
                f.write(f"- Type: {data[3]}\n\n")

                f.write("### Column types\n")
                for col, typ in data[4].items():
                    f.write(f"- {col}: {typ}\n")
                f.write("\n")

                f.write("### NaN counts\n")
                for col, cnt in data[5].items():
                    f.write(f"- {col}: {cnt}\n")
                f.write("\n")

                f.write("### Duplicated columns\n")
                for col_pair in data[6]:
                    f.write(f"- {col_pair}\n")
                f.write("\n")

                f.write("### Numeric stats (min, max, mean)\n")
                for col, vals in data[7].items():
                    f.write(f"- {col}: {vals}\n")
                f.write("\n")

                f.write("### Head of dataset\n")
                f.write(dataset.head().to_markdown())
                f.write("\n\n")
            else:
                f.write("Dataset is empty — no further analysis performed.\n\n")

    print(f"Data quality report saved to: {output_file}")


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


def Ridge(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    alphas: list,
    train_cols: list,
) -> dict:
    
    """
    Entrena modelos Ridge (Logistic Regression con L2) para distintos valores
    de alpha (C).
    """

    results = {}

    for alpha in alphas:
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(penalty="l2", C=alpha, solver="lbfgs", max_iter=5000),
        )

        pipe.fit(x_train[train_cols], y_train)

        y_pred = pipe.predict_proba(x_val[train_cols])[:, 1]

        results[alpha] = (y_pred, y_val)

    return results


def Lasso(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    alphas: list,
    train_cols: list,
) -> dict:
    
    """
    Entrena modelos Lasso (Logistic Regression con L1) para distintos
    valores de alpha.
    """

    results = {}

    for alpha in alphas:
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                penalty="l1", C=alpha, solver="liblinear", max_iter=5000
            ),
        )

        pipe.fit(x_train[train_cols], y_train)

        y_pred = pipe.predict_proba(x_val[train_cols])[:, 1]

        results[alpha] = (y_pred, y_val)

    return results


def plot_ROC_PR(results_generael: dict) -> dict:

    """
    - Dibuja curvas ROC y Precision-Recall para todos los modelos y alphas,
    incluyendo el baseline.
    - Devuelve la mejor alpha de Ridge y Lasso según ROC AUC.
    - Returns: best_combinations: dict con la mejor alpha para 'ridge' y 'lasso'
    """

    colors = [
        "blue",
        "green",
        "red",
        "orange",
        "purple",
        "brown",
        "cyan",
        "magenta",
        "yellow",
        "black",
        "pink",
        "lime",
        "teal",
        "navy",
        "maroon",
        "gold",
        "violet",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    ax_roc, ax_pr = axes

    color_idx = 0
    best_combinations = {
        "ridge": {"alpha": None, "auc": 0},
        "lasso": {"alpha": None, "auc": 0},
    }

    # Recorremos modelos y alphas
    for model_name, model_results in results_generael.items():
        for alpha, (y_pred, y_true) in model_results.items():
            color = colors[color_idx % len(colors)]
            color_idx += 1

            label_suffix = (
                f"{model_name} alpha={alpha}"
                if model_name != "baseline"
                else "baseline"
            )

            # ROC
            fpr, tpr, _ = roc_curve(y_true, y_pred)
            roc_auc = auc(fpr, tpr)
            ax_roc.plot(
                fpr, tpr, color=color, lw=2, label=f"{label_suffix} (AUC={roc_auc:.2f})"
            )

            # Precision-Recall
            precision, recall, _ = precision_recall_curve(y_true, y_pred)
            pr_auc = auc(recall, precision)
            ax_pr.plot(
                recall,
                precision,
                color=color,
                lw=2,
                label=f"{label_suffix} (AUC={pr_auc:.2f})",
            )

            # Guardamos el mejor alpha según ROC AUC
            if model_name in ["ridge", "lasso"]:
                if roc_auc > best_combinations[model_name]["auc"]:
                    best_combinations[model_name]["auc"] = roc_auc
                    best_combinations[model_name]["alpha"] = alpha

    # Formato ROC
    ax_roc.plot([0, 1], [0, 1], color="grey", linestyle="--")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve")
    ax_roc.legend(loc="lower right", fontsize=8)
    ax_roc.grid(True)

    # Formato PR
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curve")
    ax_pr.legend(loc="lower left", fontsize=8)
    ax_pr.grid(True)

    plt.tight_layout()
    plt.show()

    return best_combinations


def var_imp(
    x_train: pd.DataFrame, y_train: pd.Series, best_alphas: dict, train_cols: list
) -> tuple[pd.DataFrame, pd.DataFrame]:
    
    best_ridge_alpha = best_alphas["ridge"]["alpha"]
    best_lasso_alpha = best_alphas["lasso"]["alpha"]

    # Ridge (L2)
    pipe_l2 = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            penalty="l2", C=best_ridge_alpha, solver="lbfgs", max_iter=5000
        ),
    )
    pipe_l2.fit(x_train[train_cols], y_train)
    pipe_coeff_l2 = pd.DataFrame(
        {
            "features": train_cols,
            "importance": np.abs(pipe_l2.named_steps["logisticregression"].coef_[0]),
            "regularisation": ["l2"] * len(train_cols),
        }
    ).sort_values("importance", ascending=True)

    # Lasso (L1)
    pipe_l1 = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            penalty="l1", C=best_lasso_alpha, solver="saga", max_iter=5000
        ),
    )
    pipe_l1.fit(x_train[train_cols], y_train)
    pipe_coeff_l1 = pd.DataFrame(
        {
            "features": train_cols,
            "importance": np.abs(pipe_l1.named_steps["logisticregression"].coef_[0]),
            "regularisation": ["l1"] * len(train_cols),
        }
    ).sort_values("importance", ascending=True)

    return pipe_coeff_l2, pipe_coeff_l1


def plot_coeff_imp(pipe_coeff_l2: pd.DataFrame, pipe_coeff_l1: pd.DataFrame) -> None:
    
    pipe_coeffs = pd.concat([pipe_coeff_l2, pipe_coeff_l1])

    # Convert to categorical
    pipe_coeffs["features"] = pd.Categorical(pipe_coeffs["features"])
    order_columns = pipe_coeff_l2.sort_values(by="importance", ascending=False)[
        "features"
    ]

    plt.figure(figsize=(10, 8))

    sns.barplot(
        data=pipe_coeffs,
        x="importance",
        y="features",
        hue="regularisation",  # Distingue L1 de L2 por color
        order=order_columns,
        palette={"l2": "skyblue", "l1": "orange"},
    )

    plt.title("Feature Importance (L2 vs L1)")
    plt.xlabel("Importance")
    plt.ylabel("Features")
    plt.tight_layout()
    plt.show()
