import dotenv as dotenvconfig
import os as os

""" Defintion of different constants and load of private data that is stored in .env"""

dotenvconfig.load_dotenv()

user_key_id = os.getenv("user_key_id")
user_key_pass = os.getenv("acces_key")
prefix = os.getenv("prefix_module_2_2")
bucket_name = os.getenv("bucket_name_module_2_2")
output_dir = "data/module_2/module_2_2"
report_dir = "src/module_2/module_2_2/documentation/data_quality_report"
