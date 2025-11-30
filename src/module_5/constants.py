

technical_features = ['close_0', 'close_sp500_0', 'close_365', 'close_sp500_365',
    'close__minus_120', 'close_sp500__minus_120', 'close__minus_365',
    'close_sp500__minus_365', 'close__minus_730', 'close_sp500__minus_730',
    'stock_change_365','stock_change_div_365', 'sp500_change_365', 'stock_change__minus_120',
    'sp500_change__minus_120', 'stock_change__minus_365',
    'sp500_change__minus_365', 'stock_change__minus_730','sp500_change__minus_730',
    'std__minus_365','std__minus_730','std__minus_120']

# number of trees in lightgbm
n_trees = 40
minimum_number_of_tickers = 1500
# Number of the quarters in the past to train
n_train_quarters = 36
# number of tickers to make the portfolio
top_n = 10

file_data_dir = "data/module_5/financials_against_return.feather"

plot_data_dir_save = "src/module_5/plots"