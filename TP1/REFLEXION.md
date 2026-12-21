Which model is the best? Can you prove it?
* Yes , the interface (or search_runs) sorts the runs by F1 score, and the results are timestamped and saved.

Can you give back exactly the model of Trial 1?
* Yes , mlflow.sklearn.load_model("runs:/<id>/model") reloads the model from a specific run.

Can a classmate reproduce your work on another machine?
Partly , the code (Git), parameters, and library versions (via the run's requirements.txt) are tracked, but replicating an identical environment still requires Docker