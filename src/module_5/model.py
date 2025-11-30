import warnings
import lightgbm as lgb
import numpy as np
from src.module_5.data_part import get_columns_to_remove,split_train_test_by_period,get_columns_to_remove_2
from src.module_5.utils import top_wt_performance
from src.module_5.constants import top_n

warnings.filterwarnings('ignore')


def train_model(train_set, test_set, n_estimators=300):
    columns_to_remove = get_columns_to_remove()

    X_train = train_set.drop(columns=columns_to_remove, errors="ignore")
    X_test = test_set.drop(columns=columns_to_remove, errors="ignore")
    
    y_train = train_set["target"]
    y_test = test_set["target"]

    lgb_train = lgb.Dataset(X_train, y_train)
    lgb_test = lgb.Dataset(X_test, y_test, reference=lgb_train)

    eval_result = {}

    params = {
        "random_state": 1,
        "verbosity": -1,
        "n_jobs": 10,
        "n_estimators": n_estimators,
        "objective": "binary",
        "metric": "binary_logloss"
    }

    # Wrapper to satisfy LightGBM's expected signature
    def make_top_eval(train_set, test_set, top_n):
        def _eval(preds, dataset):
            return top_wt_performance(preds, train_set, test_set, top_n)
        return _eval

    model = lgb.train(
        params=params,
        train_set=lgb_train,
        valid_sets=[lgb_test, lgb_train],
        feval=[make_top_eval(train_set, test_set, top_n)],
        callbacks=[lgb.record_evaluation(eval_result=eval_result)]
    )

    return model, eval_result, X_train, X_test


def run_model_for_execution_date(data_set,execution_date,all_results,all_predicted_tickers_list,all_models,n_estimators,n_train_quarters,include_nulls_in_test = False):
        global train_set
        global test_set
        # split the dataset between train and test
        train_set, test_set = split_train_test_by_period(data_set,execution_date,n_train_quarters,include_nulls_in_test = include_nulls_in_test)
        train_size, _ = train_set.shape
        test_size, _ = test_set.shape
        model = None
        X_train = None
        X_test = None
        
        # if both train and test are not empty
        if train_size > 0 and test_size>0:
            model, evals_result, X_train, X_test = train_model(train_set,
                                                              test_set,
                                                              n_estimators = n_estimators)
            
            test_set['prob'] = model.predict(X_test)
            predicted_tickers = test_set.sort_values('prob', ascending = False)
            predicted_tickers["execution_date"] = execution_date
            all_results[(execution_date)] = evals_result
            all_models[(execution_date)] = model
            all_predicted_tickers_list.append(predicted_tickers)
        return all_results,all_predicted_tickers_list,all_models,model,X_train,X_test


def train_model_2(train_set, test_set, n_estimators=300):
    
    columns_to_remove = get_columns_to_remove()

    X_train_raw = train_set.drop(columns=columns_to_remove, errors="ignore")
    X_test_raw = test_set.drop(columns=columns_to_remove, errors="ignore")

    final_columns = sorted(list(X_train_raw.columns.intersection(X_test_raw.columns)))

    X_train = X_train_raw[final_columns].copy()
    X_test = X_test_raw[final_columns].copy()

    y_train = train_set["target"].copy()
    y_test = test_set["target"].copy()

    lgb_train = lgb.Dataset(X_train, y_train)
    lgb_test = lgb.Dataset(X_test, y_test, reference=lgb_train)

    eval_result = {}

    params = {
        "random_state": 1,
        "verbosity": -1,
        "n_jobs": 10,
        "n_estimators": n_estimators,
        "learning_rate": 1e-3,
        "objective": "binary",
        "metric": "binary_logloss"
    }

    def make_top_eval(train_set, test_set, top_n):
        def _eval(preds, dataset):
            return top_wt_performance(preds, train_set, test_set, top_n)
        return _eval

    model = lgb.train(
        params=params,
        train_set=lgb_train,
        valid_sets=[lgb_test, lgb_train],
        feval=[make_top_eval(train_set, test_set, top_n)],
        callbacks=[lgb.record_evaluation(eval_result=eval_result)]
    )

    return model, eval_result, X_train, X_test


def run_model_for_execution_date_2(
    data_set,
    execution_date,
    all_results,
    all_predicted_tickers_list,
    all_models,
    n_estimators,
    n_train_quarters,
    include_nulls_in_test=False
):

    train_set, test_set = split_train_test_by_period(
        data_set,
        execution_date,
        n_train_quarters,
        include_nulls_in_test=include_nulls_in_test
    )

    train_size = len(train_set)
    test_size = len(test_set)

    model = None
    X_train = None
    X_test = None

    if train_size > 0 and test_size > 0:

        model, evals_result, X_train, X_test = train_model_2(
            train_set,
            test_set,
            n_estimators=n_estimators
        )


        test_set = test_set.copy()
        test_set["prob"] = model.predict(X_test)

        predicted_tickers = (
            test_set.sort_values("prob", ascending=False)
        ).copy()
        predicted_tickers["execution_date"] = execution_date

        all_results[execution_date] = evals_result
        all_models[execution_date] = {
            "model": model,
            "X_test": X_test.copy(),
            "y_test": test_set["target"].copy()
        }

        all_predicted_tickers_list.append(predicted_tickers)

    return all_results, all_predicted_tickers_list, all_models, model, X_train, X_test



def train_model_3(technical_features,train_set, test_set, n_estimators=300):
    
    columns_to_remove = get_columns_to_remove_2(technical_features)

    X_train_raw = train_set.drop(columns=columns_to_remove, errors="ignore")
    X_test_raw = test_set.drop(columns=columns_to_remove, errors="ignore")

    final_columns = sorted(list(X_train_raw.columns.intersection(X_test_raw.columns)))

    X_train = X_train_raw[final_columns].copy()
    X_test = X_test_raw[final_columns].copy()

    y_train = train_set["target"].copy()
    y_test = test_set["target"].copy()

    lgb_train = lgb.Dataset(X_train, y_train)
    lgb_test = lgb.Dataset(X_test, y_test, reference=lgb_train)

    eval_result = {}

    params = {
        "random_state": 1,
        "verbosity": -1,
        "n_jobs": 10,
        "n_estimators": n_estimators,
        "learning_rate": 1e-3,
        "objective": "binary",
        "metric": "binary_logloss"
    }

    def make_top_eval(train_set, test_set, top_n):
        def _eval(preds, dataset):
            return top_wt_performance(preds, train_set, test_set, top_n)
        return _eval

    model = lgb.train(
        params=params,
        train_set=lgb_train,
        valid_sets=[lgb_test, lgb_train],
        feval=[make_top_eval(train_set, test_set, top_n)],
        callbacks=[lgb.record_evaluation(eval_result=eval_result)]
    )

    return model, eval_result, X_train, X_test


def run_model_for_execution_date_3(
    technical_feautres,
    data_set,
    execution_date,
    all_results,
    all_predicted_tickers_list,
    all_models,
    n_estimators,
    n_train_quarters,
    include_nulls_in_test=False
):

    train_set, test_set = split_train_test_by_period(
        data_set,
        execution_date,
        n_train_quarters,
        include_nulls_in_test=include_nulls_in_test
    )

    train_size = len(train_set)
    test_size = len(test_set)

    model = None
    X_train = None
    X_test = None

    if train_size > 0 and test_size > 0:

        model, evals_result, X_train, X_test = train_model_3(
            technical_feautres,
            train_set,
            test_set,
            n_estimators=n_estimators
        )


        test_set = test_set.copy()
        test_set["prob"] = model.predict(X_test)

        predicted_tickers = (
            test_set.sort_values("prob", ascending=False)
        ).copy()
        predicted_tickers["execution_date"] = execution_date

        all_results[execution_date] = evals_result
        all_models[execution_date] = {
            "model": model,
            "X_test": X_test.copy(),
            "y_test": test_set["target"].copy()
        }

        all_predicted_tickers_list.append(predicted_tickers)

    return all_results, all_predicted_tickers_list, all_models, model, X_train, X_test
