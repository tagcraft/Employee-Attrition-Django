import json

from django.shortcuts import render

from .ml_model import predict_attrition, get_job_role_choices, ModelLoadError

JOB_SATISFACTION_CHOICES = [1, 2, 3, 4]
WORK_LIFE_BALANCE_CHOICES = [1, 2, 3, 4]
OVERTIME_CHOICES = ["Yes", "No"]


def home(request):
    """
    GET  -> render the input form.
    POST -> run the prediction and render the result dashboard.

    This mirrors the single Flask route in the original app.py, split into
    Django's GET/POST handling on one view (same behavior, same URL).
    """
    try:
        job_roles = get_job_role_choices()
    except ModelLoadError as e:
        return render(request, 'predictor/model_error.html', {'error': str(e)})

    if request.method == "POST":
        try:
            employee_data = {
                "Age": int(request.POST["Age"]),
                "MonthlyIncome": int(request.POST["MonthlyIncome"]),
                "JobRole": request.POST["JobRole"],
                "OverTime": request.POST["OverTime"],
                "DistanceFromHome": int(request.POST["DistanceFromHome"]),
                "JobSatisfaction": int(request.POST["JobSatisfaction"]),
                "WorkLifeBalance": int(request.POST["WorkLifeBalance"]),
                "TotalWorkingYears": int(request.POST["TotalWorkingYears"]),
            }
        except (KeyError, ValueError) as e:
            return render(request, 'predictor/index.html', {
                'job_roles': job_roles,
                'overtime_choices': OVERTIME_CHOICES,
                'job_satisfaction_choices': JOB_SATISFACTION_CHOICES,
                'work_life_balance_choices': WORK_LIFE_BALANCE_CHOICES,
                'error': f"Invalid input: {e}",
            })

        try:
            result = predict_attrition(employee_data)
        except (ValueError, ModelLoadError) as e:
            return render(request, 'predictor/index.html', {
                'job_roles': job_roles,
                'overtime_choices': OVERTIME_CHOICES,
                'job_satisfaction_choices': JOB_SATISFACTION_CHOICES,
                'work_life_balance_choices': WORK_LIFE_BALANCE_CHOICES,
                'error': str(e),
            })

        pred = result["prediction"]
        proba = result["probability"]
        feature_importance = result["feature_importance"]

        result_text = "Yes, Employee may leave 😟" if pred == 1 else "No, Employee will stay 🙂"

        top_features = sorted(
            feature_importance, key=lambda x: x["importance"], reverse=True
        )[:3]
        for f in top_features:
            f["color"] = "danger" if pred == 1 else "success"

        explanations = []
        for f in top_features:
            if pred == 1:
                explanations.append(f"High {f['feature']} is increasing attrition risk.")
            else:
                explanations.append(f"{f['feature']} is contributing positively to retention.")

        return render(request, 'predictor/result.html', {
            'result': result_text,
            'probability': proba,
            'details': employee_data,
            'importance': json.dumps(feature_importance),
            'top_features': top_features,
            'explanations': explanations,
        })

    return render(request, 'predictor/index.html', {
        'job_roles': job_roles,
        'overtime_choices': OVERTIME_CHOICES,
        'job_satisfaction_choices': JOB_SATISFACTION_CHOICES,
        'work_life_balance_choices': WORK_LIFE_BALANCE_CHOICES,
    })
