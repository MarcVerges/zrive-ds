import dotenv as dotenvconfig
import os as os

""" Defintion of different constants and load of private data that is stored in .env"""

dotenvconfig.load_dotenv()

""" The data is the same as module_2_2 so that's why the keys are equal"""

user_key_id = os.getenv("user_key_id")
user_key_pass = os.getenv("acces_key")
prefix = os.getenv("prefix_module_2_2")
bucket_name = os.getenv("bucket_name_module_2_2")
output_dir = "data/module_2/module_2_2"
report_dir = "src/module_3/documentation/data_quality_report"


""" Parameter specially for the bussines requests"""

datasets_names_values = {"train": 0.7, "valid": 0.2, "test": 0.1}

datasets_min_prod = 5

""" Parameters for the regularisation in Lasso and Ridge"""

alphas = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]
