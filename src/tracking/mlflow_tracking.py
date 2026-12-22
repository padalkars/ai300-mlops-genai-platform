import mlflow
import pandas as pd
from pathlib import Path
from collections import defaultdict 

class ExperimentTracking:
    # Local tracking
    command_string = "mlflow server --port 5000"
    
    def __init__(self, exp_name, tracking_uri="http://localhost:5000"):
        self.exp_name = exp_name
        self.tracking_uri = tracking_uri
        mlflow.set_tracking_uri(self.tracking_uri)
        experiment = mlflow.get_experiment_by_name(exp_name)
        if experiment is None:
            self.experiment_id = mlflow.create_experiment(
                exp_name,
                artifact_location=Path.cwd().joinpath("mlruns").as_uri(),
                tags={"version": "v1", "priority": "P1"},
            )
        else:
            self.experiment_id = experiment.experiment_id

        mlflow.set_experiment(experiment_id=self.experiment_id)

    def verify_connection(self):
        with mlflow.start_run():
            mlflow.log_param("test_param", "test_value")
            print("Successfully connected to MLflow!")

    def logging(self, result_data:dict|pd.DataFrame):
        """
        Artifacts, Metrics, Models
        Input:-
            result_data:- A dictionary contatining metrics and corresponding values.
        """
        with mlflow.start_run():
            # Conver the result_data in the form of a dictionary
            if(type(result_data)==pd.DataFrame):
                column_names = result_data.columns.tolist()
                result_data = {col: result_data[col] for col in column_names} 
                mlflow.log_metrics(result_data)
            elif(type(result_data)==dict):
                mlflow.log_metrics(result_data)
            
            experiment = mlflow.get_experiment(self.experiment_id)
            print(f"Name: {experiment.name}")
            print(f"Experiment_id: {experiment.experiment_id}")
            print(f"Artifact Location: {experiment.artifact_location}")
            print(f"Tags: {experiment.tags}")
            print(f"Lifecycle_stage: {experiment.lifecycle_stage}")