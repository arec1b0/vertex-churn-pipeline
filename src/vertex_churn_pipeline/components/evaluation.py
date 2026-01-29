from kfp.dsl import component, Input, Metrics, Output, HTML

@component(base_image="python:3.10")
def model_evaluation_component(
    metrics: Input[Metrics],
    thresholds_dict_str: str,
    deploy_decision: Output[HTML]
) -> str:
    """
    Evaluates model metrics against thresholds.
    Returns 'true' if model passes, 'false' otherwise.
    """
    import json
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # Parse thresholds (passed as JSON string)
    # Example: '{"roc_auc": 0.7, "accuracy": 0.8}'
    try:
        thresholds = json.loads(thresholds_dict_str)
    except json.JSONDecodeError:
        logger.error(f"Invalid JSON string for thresholds: {thresholds_dict_str}")
        raise ValueError("Thresholds must be a valid JSON string.")

    # Access metrics logged by the training step
    # Note: KFP Metrics artifact stores data in .metadata
    logged_metrics = metrics.metadata
    
    logger.info(f"Logged Metrics: {logged_metrics}")
    logger.info(f"Thresholds: {thresholds}")

    decision = True
    report_html = "<h3>Model Evaluation Report</h3><ul>"

    for metric_name, threshold_val in thresholds.items():
        if metric_name not in logged_metrics:
            logger.warning(f"Metric {metric_name} not found in training output.")
            report_html += f"<li><span style='color:orange'>WARNING</span>: {metric_name} missing.</li>"
            continue
        
        actual_val = logged_metrics[metric_name]
        
        if actual_val < threshold_val:
            decision = False
            status = "<span style='color:red'>FAILED</span>"
            logger.info(f"Metric {metric_name} failed: {actual_val} < {threshold_val}")
        else:
            status = "<span style='color:green'>PASSED</span>"
            logger.info(f"Metric {metric_name} passed: {actual_val} >= {threshold_val}")

        report_html += f"<li>{metric_name}: {actual_val:.4f} (Threshold: {threshold_val}) - {status}</li>"

    report_html += "</ul>"
    
    if decision:
        report_html += "<h4>Result: <span style='color:green'>DEPLOY</span></h4>"
        return "true"
    else:
        report_html += "<h4>Result: <span style='color:red'>DO NOT DEPLOY</span></h4>"
        return "false"