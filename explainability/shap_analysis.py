import shap

explainer = shap.Explainer(
    prediction_function,
    background_data
)

shap_values = explainer(test_data)

shap.plots.bar(shap_values)