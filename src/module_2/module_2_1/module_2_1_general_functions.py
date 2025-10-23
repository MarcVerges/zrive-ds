import boto3
import os as os
import pandas as pd
from itertools import combinations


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
        if filename.endswith(".parquet"):
            path = os.path.join(output_dir, filename)
            name = os.path.splitext(filename)[0]
            datasets[name] = pd.read_parquet(path)

    return datasets


def general_check(dataset: pd.DataFrame) -> list:
    """Return basic info about the dataset:
    [is_empty, rows, columns, type_of_object]
    """
    ret = []

    if dataset.empty:
        return [True]

    rows, columns = dataset.shape
    ret = [False, rows, columns, str(type(dataset))]
    return ret


def type_NaN_data(dataset: pd.DataFrame) -> list[dict]:
    """Return a list with two dicts:
    [ {column: dtype}, {column: NaN_count} ]
    """
    types = dataset.dtypes.apply(lambda x: str(x)).to_dict()
    nulls = dataset.isna().sum().to_dict()
    return [types, nulls]


def duplicate_columns(dataset: pd.DataFrame) -> list[tuple]:
    """Return list of tuples of duplicate numeric columns."""
    dup_cols = []
    numeric_cols = [
        col for col in dataset.columns if pd.api.types.is_numeric_dtype(dataset[col])
    ]

    for col1, col2 in combinations(numeric_cols, 2):
        if dataset[col1].equals(dataset[col2]):
            dup_cols.append((col1, col2))

    return dup_cols or [("no_match", "no_match")]


def calculation_min_max_str(dataset: pd.DataFrame) -> dict:
    """Return {column: [max, min, mean]} for numeric or date columns."""
    ret = {}

    for col in dataset.columns:
        series = dataset[col]
        if pd.api.types.is_numeric_dtype(series):
            ret[col] = [series.max(), series.min(), series.mean()]
        elif pd.api.types.is_datetime64_any_dtype(series):
            ret[col] = [series.max(), series.min(), "n/a"]
        else:
            ret[col] = ["not_numerical"] * 3

    return ret


def sanity_check(dataset: pd.DataFrame, name: str = "dataset") -> dict:
    """Run all checks on a single DataFrame and return a summary dict."""
    list_res = general_check(dataset)

    if not list_res[0]:  # Only continue if not empty
        type_nan = type_NaN_data(dataset)
        dup = duplicate_columns(dataset)
        stats = calculation_min_max_str(dataset)

        list_res.extend(type_nan)
        list_res.append(dup)
        list_res.append(stats)

    return {name: list_res}


def show_data_quality(data_quality: dict, dataset: pd.DataFrame, number: int) -> None:
    """Generate Markdown report for a single dataset."""
    output_file = (
        f"src/module_2/module_2_1/documentation/data_quality_report{number}.md"
    )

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

    print(f"✅ Data quality report saved to: {output_file}")
