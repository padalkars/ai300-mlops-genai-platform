from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression as LR
from src.training.splitting import Splitting
from src.training.EDA.get_stats import Statistics
from src.training.modelling import Modeling
from src.training.cross_validation import CrossValidation as CV
from src.training.evaluate import Evaluate
from src import ExperimentTracking as ET

data_csv_path = Path(__file__).parent.parent.parent / "data"

data = pd.read_csv(data_csv_path / "bank+marketing" / "bank" / "bank-full.csv", sep=";")

# Entire data
stats_instance = Statistics(data=data)
overall_stats = stats_instance.get_stats()
overall_stats.to_csv(data_csv_path / "overall_stats.csv")

# Variable types and their seggregation based on their type
target_var = "y"
categorical_vars = stats_instance.categorical_vars
continuous_vars = stats_instance.continuous_vars

# Convert target variable to numberic class values
target_map_dict = {"no":0, "yes":1}
data["target_numeric_label"] = data[target_var].map(target_map_dict)

# Split the data into training and test sets
selected_features = continuous_vars
split_instance = Splitting(raw_data=data, target_var="target_numeric_label", independent_vars=selected_features)

# 80-20 train test split
X_train, y_train, X_test, y_test = split_instance.data_split(test_size=0.20)

# Cross Validation
lr = LR(max_iter=500, solver="liblinear")
# y_train_df = pd.DataFrame(y_train)
train_data = pd.concat([X_train, y_train], axis=1)
train_data = train_data.reset_index()

cv_instance = CV(target_var="target_numeric_label", independent_vars=continuous_vars, train_data=train_data,
                algo_object=lr)
stratified_folds = cv_instance.stratified_folds()

CV_results = pd.DataFrame({"Folds":[]})
tracking = ET(exp_name="Banking Fraud")

parent_run_id = tracking.invoke_parent()

for fold_num,data_tup in enumerate(stratified_folds):
    train_data, test_data = data_tup
    X_train, y_train = train_data[continuous_vars], train_data["target_numeric_label"]
    X_test, y_test = test_data[continuous_vars], test_data["target_numeric_label"]
    
    # Fold results
    results = cv_instance.training(X_train, y_train, X_test, y_test, features=continuous_vars, fold_num=fold_num+1)
    results["Folds"] = fold_num+1
    
    CV_results = pd.concat([CV_results, results], axis=0)

    # Train/Test --> Fold wise (Train_F0, Test_F0, Train_F1, Test_F1, ....)
    train_results = results.loc[results["Data Set"]=="Train Data_Fold_"+str(fold_num+1)].drop("Data Set", axis=1)
    test_results = results.loc[results["Data Set"]=="Test Data_Fold_"+str(fold_num+1)].drop("Data Set", axis=1)
    
    train_result_dict = {col:train_results[col][0] for col in train_results.columns}
    test_result_dict = {col:test_results[col][0] for col in test_results.columns}

    tracking.logging(result_data=train_result_dict, parent_run_id=parent_run_id, is_child_run=True, run_name="Train Data_Fold_"+str(fold_num+1))
    tracking.logging(result_data=test_result_dict, parent_run_id=parent_run_id, is_child_run=True, run_name="Test Data_Fold_"+str(fold_num+1))
    
    print({"Train Data_Fold_"+str(fold_num) :train_result_dict})
    print({"Test Data_Fold_"+str(fold_num) :test_result_dict})

# End the parent run
tracking.end_parent_run(parent_run_id=parent_run_id)

# Modelling
modelling_instance = Modeling(X_train, y_train, X_test, y_test, lr, model_name="Logistic_Regression")
trained_model, train_test_results = modelling_instance.driver(features=continuous_vars)
