import module_2.module_2_1.module_2_1_constants as keys
import module_2.module_2_1.module_2_1_general_functions as func_general
import module_2.module_2_1.module_2_1_specific_functions as func_spec
import os


def main():
    print(
        """
        Select the task(s) you want to perform:
        - 1. Perform sanity check and show basic information of the data 1 (General)
        - 2. Perform Data integrity analysis (General)
        - 3. Perform Data Cleaning (Specific)
        - 4. Perform sanity check and show basic information of the data 2 (General)
        - 5. Hypothesis 1
        - 6. Hypothesis 2
        - 7. Hypothesis 3
    """
    )

    choices = input("Enter the numbers separated by spaces: ")

    # Convertir la entrada a lista de enteros
    tasks = [int(x) for x in choices.split()]
    print(f"You selected: {tasks}")

    if any(x in tasks for x in [5, 6, 7]):
        tasks.extend([2, 3])

    """ If not downloaded we download the data"""
    # Lista solo archivos que no terminen en .md
    files = [f for f in os.listdir(keys.output_dir) if not f.endswith(".md")]

    if not os.path.exists(keys.output_dir) or len(files) == 0:
        func_general.download_data(
            keys.user_key_id,
            keys.user_key_pass,
            keys.prefix,
            keys.bucket_name,
            keys.output_dir,
        )

    datasets = func_general.get_data(keys.output_dir)

    if 1 in tasks:
        """1. Sanity check - general"""
        sanity_results = func_general.sanity_check(datasets)
        func_general.show_data_quality(sanity_results, datasets, 1)

    if 2 in tasks:
        """2. Data - Integrity"""
        # Makes sure there are no CP keys repeated
        list_of_id_to_check = ["user_id", "variant_id", "id"]
        table_names = ["users", "inventory", "orders"]
        func_spec.id_solve(datasets, list_of_id_to_check, table_names)

    if 3 in tasks:
        """Data - Cleaning"""
        # Puts the correct type of variable
        type_fixed_data_set = func_spec.fix_column_types(datasets)

    if 4 in tasks:
        """4. Sanity check - general"""
        sanity_results = func_general.sanity_check(type_fixed_data_set)
        func_general.show_data_quality(sanity_results, datasets, 2)

    if 5 in tasks:
        """Development of hypotesis 1"""
        func_spec.hypotesis1(type_fixed_data_set)

    if 6 in tasks:
        """Development of hypotesis 2"""
        func_spec.hypotesis2(type_fixed_data_set)

    if 7 in tasks:
        """Development of hypotesis 3"""
        func_spec.hypotesis3(type_fixed_data_set)


if __name__ == "__main__":
    main()
