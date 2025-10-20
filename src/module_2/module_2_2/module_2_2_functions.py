import boto3
import os as os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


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


def hypotesis_1(data: pd.DataFrame) -> None:
    """
    Hipótesis 1: A mayor descuento (discount_pct), mayor
    probabilidad de compra (outcome).
    """

    # Agrupar por rangos de descuento
    data["discount_bin"] = pd.cut(data["discount_pct"], bins=10)
    discount_outcome = data.groupby("discount_bin")["outcome"].mean().reset_index()

    # Graficar
    plt.figure(figsize=(10, 5))
    sns.barplot(data=discount_outcome, x="discount_bin", y="outcome", color="skyblue")
    plt.xticks(rotation=45)
    plt.title("Relación entre descuento (%) y tasa de compra")
    plt.xlabel("Rango de descuento (%)")
    plt.ylabel("Tasa media de compra")
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.show()


def hypotesis_2(data: pd.DataFrame) -> None:
    """
    Hipótesis 2: Los productos más populares globalmente (global_popularity)
    tienden a ser comprados con más frecuencia.
    """

    data["popularity_bin"] = pd.qcut(data["global_popularity"], q=10, duplicates="drop")
    popularity_outcome = data.groupby("popularity_bin")["outcome"].mean().reset_index()

    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=popularity_outcome, x="popularity_bin", y="outcome", color="salmon"
    )
    plt.xticks(rotation=45)
    plt.title("Popularidad global vs tasa de compra")
    plt.xlabel("Deciles de popularidad global")
    plt.ylabel("Tasa media de compra")
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.show()


def hypotesis_3(data: pd.DataFrame) -> None:
    """
    Hipótesis 3: Los usuarios con más pedidos previos (user_order_seq)
    son más propensos a completar una compra (outcome = 1).
    """

    data["order_seq_bin"] = pd.cut(data["user_order_seq"], bins=10)
    print(data.head())
    experience_outcome = data.groupby("order_seq_bin")["outcome"].mean().reset_index()

    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=experience_outcome, x="order_seq_bin", y="outcome", color="lightgreen"
    )
    plt.xticks(rotation=45)
    plt.title("Experiencia del usuario (nº de pedidos) vs tasa de compra")
    plt.xlabel("Rango de número de pedidos previos")
    plt.ylabel("Tasa media de compra")
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.show()
