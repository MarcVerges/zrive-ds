import pandas as pd
import time
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor  
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import matplotlib.pyplot as plt
import pickle
import os



def generate_rf_sample(x_train: pd.DataFrame, y_train: pd.Series, sample_size_tree: float):
    """
    Generates a random bootstrap sample from the training data.
    - sample_size_tree: float between 0 and 1 representing the fraction of the data
    used by each tree.
    """
    n_samples = int(len(x_train) * sample_size_tree)
    sample_indices = x_train.sample(n=n_samples, replace=True, random_state=None).index
    return x_train.loc[sample_indices], y_train.loc[sample_indices]


def random_forest(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    number_of_trees: int,
    varaible_at_split: str,
    sample_size_tree: float,
    train_cols: list,
) -> dict:

    """
    Trains different random forests based on the input hyperparameters
    - number_of_trees = number of trees used
    - varaible_at_split = number of varaibles that are selected randomly at each split
    - sample_size_tree = the percentage of the orginal sample that is given to the trees
    """
    
    # we generate the sample

    x_boot, y_boot = generate_rf_sample(x_train, y_train, sample_size_tree)
    start_time = time.time() 

    # we train the random forets

    model = make_pipeline(
            StandardScaler(),
            RandomForestRegressor(
                n_estimators=number_of_trees,
                max_features=varaible_at_split,
                n_jobs=-1,
                random_state=42,
                bootstrap=True,
            ),
        )
    
    model.fit(x_boot[train_cols], y_boot)
    y_pred = pd.Series(model.predict(x_val[train_cols]), index=y_val.index)

    elapsed_time = time.time() - start_time
    print(f"Finished Random Forest: trees={number_of_trees}, features={varaible_at_split}, sample={sample_size_tree:.2f} | Time: {elapsed_time:.2f} s\n")

    return (y_pred, y_val)


def gradient_boosting_trees(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    number_of_trees: int,
    learning_rate: float,
    tree_depth: int,
    regularization_lambda: float,
    train_cols: list,
) -> tuple:

    """
    Trains a Gradient Boosting Trees model using scikit-learn.

    Hyperparameters:
    - number_of_trees: number of boosting stages (n_estimators)
    - learning_rate: shrinkage factor applied to each tree’s contribution
    - tree_depth: maximum depth of individual regression estimators
    - regularization_lambda: L2 regularization term for the loss
    """

    start_time = time.time()

    model = make_pipeline(
        StandardScaler(),
        GradientBoostingRegressor(
            n_estimators=number_of_trees,
            learning_rate=learning_rate,
            max_depth=tree_depth,
            alpha=0.9, 
            subsample=1.0,  
            loss="squared_error",
            random_state=42,
        ),
    )

    # Fit model
    model.fit(x_train[train_cols], y_train)

    # Predict validation set
    y_pred = pd.Series(model.predict(x_val[train_cols]), index=y_val.index)

    elapsed_time = time.time() - start_time
    print(
        f"Finished Gradient Boosting: trees={number_of_trees}, "
        f"lr={learning_rate}, depth={tree_depth}, reg={regularization_lambda:.4f} | "
        f"Time: {elapsed_time:.2f}s\n"
    )

    return y_pred, y_val

