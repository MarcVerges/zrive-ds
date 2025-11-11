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
report_dir = "src/module_4/documentation/data_quality_report"


""" Parameter specially for the bussines requests"""

datasets_names_values = {"train": 0.7, "valid": 0.2, "test": 0.1}

datasets_min_prod = 5

""" Parameters for the regularisation in Lasso and Ridge"""

alphas = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]
output_file_ridge = "src/module_4/mid/ridge_results.pkl"
output_file_lasso = "src/module_4/mid/lasso_resutls.pkl"

""" Parameters for the random forest"""

number_of_trees_rf = [100, 500]
varaible_at_split_rf = ["sqrt", "log2", 0.33]
sample_size_tree_rf = [0.632, 0.8]
output_file_rf = "src/module_4/mid/random_forest_results.pkl"

""" Parameters for the Gradiend boosting trees"""

number_of_trees_gb = [100, 300]
learning_rate_gb = [0.05, 0.1]
tree_depth_gb = [3, 5]
regularization_lambda_gb = [0.0, 0.1]
output_file_gb = "src/module_4/mid/gradient_boosting_results.pkl"


''' Parameters of the choosen best model'''
best_number_of_trees_gb = 100
best_learning_rate_gb = 0.05
best_tree_depth_gb = 5
best_regularization_lambda_gb = 0.0
output_file_best_model = "src/module_4/mid/best_model.pkl"
output_file_best_simplified_model = "src/module_4/mid/best_simplified_model.pkl"


