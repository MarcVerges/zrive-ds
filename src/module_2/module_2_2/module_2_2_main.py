import module_2.module_2_2.module_2_2_functions as func
import src.module_2.module_2_2.module_2_2_constants as const
import os


def main():
    # 1. --- We generate the menu of the hypotesis we want to check ---

    print(
        """
    Select the task(s) you want to perform:
    - 1. General data info
    - 2. Hypothesis 1
    - 3. Hypothesis 2
    - 4. Hypothesis 3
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

    # 3. --- We make a basic information report of the data

    datasets = func.get_data(const.output_dir)
    feture_frame = datasets["feature_frame"]

    if 1 in tasks:
        result_sanity = func.sanity_check(feture_frame)
        func.show_data_quality(result_sanity, feture_frame, 1, const.report_dir)

    # 4. --- We call the different functions that evaluate the different hypotesis ---

    if 2 in tasks:
        func.hypotesis_1(feture_frame)
    if 3 in tasks:
        func.hypotesis_2(feture_frame)
    if 4 in tasks:
        func.hypotesis_3(feture_frame)


if __name__ == "__main__":
    main()
