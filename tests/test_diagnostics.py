from geopulse.models.diagnostics import evaluation_diagnostics


def test_confusion_matrix_and_curves_use_calibrated_holdout_predictions():
    report = evaluation_diagnostics([0, 0, 1, 1], [0.2, 0.6, 0.4, 0.8],
                                    [0.1, 0.4, 0.7, 0.9], 0.5)
    assert report["confusion_matrix"] == [[2, 0], [0, 2]]
    assert report["rows"] == 4
    assert report["curves"]["calibrated"]["roc"][-1]["true_positive_rate"] == 1
    assert report["curves"]["raw"]["calibration"]


def test_one_class_roc_is_explicitly_unavailable():
    report = evaluation_diagnostics([0, 0], [0.2, 0.3], [0.1, 0.2], 0.5)
    assert report["curves"]["calibrated"]["roc"] == []
    assert report["curves"]["calibrated"]["precision_recall"] == []
    assert report["confusion_matrix"] == [[2, 0], [0, 0]]
