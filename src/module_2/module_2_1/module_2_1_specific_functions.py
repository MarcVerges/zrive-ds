import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def id_solve(datasets: dict, list_of_id_to_check: list, table_names: list) -> dict:
    """
    This function works in the following points:
    - checks no ids are duplicated in the same entity
    - checks no ids not definied in the main entity exist in other tables

    """

    for w in range(len(list_of_id_to_check)):
        table_name = table_names[w]
        columna_nombre = list_of_id_to_check[w]

        matriz = datasets[table_name]
        checked = []
        k = 0

        print("\nBuscando duplicados en la columna user_id ... ")

        for i in range(len(matriz.index)):
            id_user_n = matriz.iloc[i][columna_nombre]

            if id_user_n not in checked:
                checked.append(id_user_n)
            else:
                k += 1

        if k > 0:
            print(
                f"--> Hay duplicados en la columna {columna_nombre} : {k}, hay que mirar como eliminarlos"
            )

        else:
            print("-->No hay duplicados en la columna id_user original")
            print("\nBuscando valores de user_id inexistentes en otras tablas")

            for name, data in datasets.items():
                for j in range(len(data.columns)):
                    if (data.columns[j] == columna_nombre) and (name != table_name):

                        for i in range(len(data.index)):
                            if isinstance(id_user_n, (list, np.ndarray)):
                                # iteramos cada elemento de la lista
                                for val in id_user_n:
                                    if val not in checked:
                                        k += 1
                            else:
                                if id_user_n not in checked:
                                    k += 1

                        print(f"-->Valores inchorentes en {name}: {k}")


def fix_column_types(datasets: dict) -> dict:
    """
    Convert the columns of the datasets to the correct types as specified.
    Columns not listed will stay the same.
    """

    for name, df in datasets.items():
        if name == "users":
            df["user_id"] = df["user_id"].astype("string")
            df["user_segment"] = df["user_segment"].astype("string")
            df["user_nuts1"] = df["user_nuts1"].astype("string")
            df["first_ordered_at"] = pd.to_datetime(
                df["first_ordered_at"], errors="coerce"
            )
            df["customer_cohort_month"] = pd.to_datetime(
                df["customer_cohort_month"], errors="coerce"
            )

        elif name == "inventory":
            df["vendor"] = df["vendor"].astype("string")
            df["product_type"] = df["product_type"].astype("string")
            # tags might be lists or strings; we leave as-is if mixed
            if df["tags"].dtype != "object":
                df["tags"] = df["tags"].astype("string")

        elif name == "orders":
            df["user_id"] = df["user_id"].astype("string")
            df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
            df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

        elif name == "regulars":
            df["user_id"] = df["user_id"].astype("string")
            df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")

        elif name == "abandoned_carts":
            df["user_id"] = df["user_id"].astype("string")
            df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
            # variant_id might be object; convert only if it looks numeric
            df["variant_id"] = pd.to_numeric(df["variant_id"], errors="ignore")

    return datasets


def hypotesis1(datasets: dict) -> None:
    """This function focueses on studing why we have so much NaN values in the
    columns refering to amount of adults, etc, cause in the other columns we don't
    have nan values"""

    users = datasets["users"]

    # Añadimos una columna para saber si hay algun valor que falta
    users["there_is_na"] = users.isna().any(axis=1)

    # We create a matrix with the months and amount of nan rows and non nan
    monthly_count = (
        users.groupby(users["customer_cohort_month"].dt.to_period("M"))["there_is_na"]
        .value_counts()
        .unstack(fill_value=0)
        .rename(columns={True: "NaN", False: "No_NaN"})
    )

    plt.figure(figsize=(10, 6))
    monthly_count.plot(kind="bar", stacked=False)

    plt.title("Comparación de Valores NaN vs No NaN")
    plt.xlabel("Mes")

    plt.xticks(rotation=45)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()


def hypotesis2(datasets: dict) -> None:
    # --- Paso 1: Explode listas y renombrar columnas ---
    abandoned_carts = datasets["abandoned_carts"]
    abandoned_exploded = abandoned_carts.explode("variant_id").rename(
        columns={"variant_id": "product_id", "created_at": "cart_date"}
    )
    abandoned_exploded["cart_date"] = pd.to_datetime(abandoned_exploded["cart_date"])

    orders = datasets["orders"]
    orders_exploded = orders.explode("ordered_items").rename(
        columns={"ordered_items": "product_id", "order_date": "order_date"}
    )
    orders_exploded["order_date"] = pd.to_datetime(orders_exploded["order_date"])

    # creamos la tabla tipo: id user, prod, order daate, cart date
    # solo para las porductos que tienen match en ambos
    merged = abandoned_exploded.merge(
        orders_exploded[["user_id", "product_id", "order_date"]],
        on=["user_id", "product_id"],
        how="left",
    )

    # comporvamos si los compraron en un mes
    merged["bought_within_1m"] = (merged["order_date"] >= merged["cart_date"]) & (
        merged["order_date"] <= merged["cart_date"] + pd.DateOffset(months=1)
    )

    # Paso 4: Contar productos comprados / no comprados
    conteo = (
        merged["bought_within_1m"]
        .value_counts()
        .rename({True: "Comprado", False: "No Comprado"})
    )

    # --- Paso 5: Graficar ---
    plt.figure(figsize=(6, 5))
    conteo.plot(kind="bar", color=["green", "red"])
    plt.ylabel("Número de productos")
    plt.title("Productos de carrito abandonado comprados dentro de 1 mes")
    plt.xticks(rotation=0)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()


def hypotesis3(datasets: dict) -> None:
    orders = datasets["orders"]
    orders_exploded = orders.explode("ordered_items").rename(
        columns={"ordered_items": "product_id"}
    )

    # frecuencia de cada producto en orders
    ventas_totales = (
        orders_exploded["product_id"]
        .value_counts()
        .rename_axis("product_id")
        .reset_index(name="total_sales")
    )

    # frecuencia de cada producto consumido por regulares
    regulars = datasets["regulars"]
    consumo_regulares = (
        regulars["variant_id"]
        .value_counts()
        .rename_axis("product_id")
        .reset_index(name="regular_consumption")
    )

    comparison = consumo_regulares.merge(ventas_totales, on="product_id", how="inner")

    # Calcular correlación

    correlacion = comparison["regular_consumption"].corr(comparison["total_sales"])
    print(f"Correlación entre consumo de regulares y ventas totales: {correlacion:.2f}")

    # scatter para visualización
    plt.figure(figsize=(8, 6))
    plt.scatter(comparison["regular_consumption"], comparison["total_sales"], alpha=0.6)
    plt.xlabel("Frecuencia consumo por regulares")
    plt.ylabel("Ventas totales")
    plt.title("Productos más consumidos por regulares vs productos más vendidos")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    # Top 10 productos más vendidos vs regulares
    top10 = comparison.sort_values("total_sales", ascending=False).head(10)
    plt.figure(figsize=(10, 5))
    plt.bar(
        top10["product_id"].astype(str),
        top10["total_sales"],
        alpha=0.7,
        label="Total Sales",
    )
    plt.bar(
        top10["product_id"].astype(str),
        top10["regular_consumption"],
        alpha=0.7,
        label="Regulars",
    )
    plt.xlabel("Producto")
    plt.ylabel("Cantidad")
    plt.title("Top 10 productos: Regulares vs Total")
    plt.legend()
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()
