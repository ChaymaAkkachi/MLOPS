How do we officially designate the model to use?
* champion alias (models:/churn-model@champion) points to the chosen version, and you can change it with one line of code.
How can an application use the model?
* Send a POST /predict request with JSON data, and the API sends back the prediction.
What happens when we change champion?
* Move the alias and restart the API—no code changes needed in the API or client apps.