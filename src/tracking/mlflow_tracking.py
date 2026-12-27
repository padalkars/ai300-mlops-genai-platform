import mlflow
import pandas as pd
from pathlib import Path
from collections import defaultdict 
from mlflow.data.pandas_dataset import PandasDataset
from mlflow.tracking import MlflowClient

class ExperimentTracking:
    # Local tracking
    command_string = "mlflow server --port 5000"
    
    def __init__(self, exp_name, is_parent_run=False, tracking_uri="http://localhost:5000"):
        self.exp_name = exp_name
        self.tracking_uri = tracking_uri
        mlflow.set_tracking_uri(self.tracking_uri)
        experiment = mlflow.get_experiment_by_name(exp_name)
        if experiment is None:
            self.experiment_id = mlflow.create_experiment(
                exp_name,
                tags={"version": "v1", "priority": "P1"},
            )
        else:
            self.experiment_id = experiment.experiment_id

        self.is_parent_run = is_parent_run
        self.active_parent_run = None        

        mlflow.set_experiment(experiment_id=self.experiment_id)

    def verify_connection(self):
        with mlflow.start_run():
            mlflow.log_param("test_param", "test_value")
            print("Successfully connected to MLflow!")

    def invoke_parent(self):
        """
        Start a parent run if it doesn't exist
        Input:- None
        Return:- parent_run_id
        """

        self.active_parent_run = mlflow.start_run()
        self.is_parent_run = True
        parent_run_id = self.active_parent_run.info.run_id
        
        return parent_run_id

    def end_parent_run(self, parent_run_id):
        
        if (self.active_parent_run and (self.active_parent_run.info.run_id == parent_run_id)):
            mlflow.end_run(status="FINISHED")
        else:
            client = MlflowClient(tracking_uri=self.tracking_uri)
            client.set_terminated(run_id=parent_run_id, status="FINISHED")

    def logging(self, result_data:dict|pd.DataFrame, parent_run_id=None, is_child_run=False, run_name=None):
        """
        Artifacts, Metrics, Models
        Input:-
            result_data:- A dictionary contatining metrics and corresponding values.
            parent_run_id:- Used in case of child runs. Need to specify the parent's run_id
            run_name:- Name of new run. The name of the fold in case of K-fold CV.
        """
        if(is_child_run):
           
            # object that acts as a context manager wrapping the run's state
            active_child_run = mlflow.start_run(run_name=run_name,
                                   experiment_id=self.experiment_id,
                                   parent_run_id=parent_run_id,
                                   nested=True,
                                   )
            
            if(isinstance(result_data, dict)):            
                mlflow.log_metrics(result_data)
                print(f"Result Logged:- {result_data}")

                experiment = mlflow.get_experiment(self.experiment_id)
            
            mlflow.end_run()

            # Get run name
            print(f"Parent run: {self.active_parent_run.info.run_id}\tChild run: {active_child_run.info.run_id}")
            print(f"Name: {self.exp_name}")
            print(f"Experiment_id: {self.experiment_id}")
            print(f"Artifact Location: {experiment.artifact_location}")
            print(f"Tags: {experiment.tags}")
            print(f"Lifecycle_stage: {experiment.lifecycle_stage}")