# Employee Attrition Prediction

A Django-based Employee Attrition Prediction dashboard that predicts whether an employee is likely to leave an organization using a **Random Forest Classifier**. The application also visualizes attrition probability, feature importance, and the top factors influencing the prediction.

## Features

* Predicts whether an employee is likely to leave.
* Uses a Random Forest Classifier for prediction.
* Takes the following employee attributes as input:

  * Age
  * Monthly Income
  * Job Role
  * OverTime
  * Distance From Home
  * Job Satisfaction
  * Work Life Balance
  * Total Working Years
* Displays an attrition probability donut chart.
* Displays feature importance using a bar chart.
* Shows the top 3 factors influencing the prediction with plain-English explanations.
* Uses trained label encoders to ensure valid categorical inputs.

## Project Structure

```text
employee_attrition_django/
│
├── manage.py
├── requirements.txt
│
├── attrition_project/
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
│
├── predictor/
│   ├── views.py
│   ├── ml_model.py
│   ├── urls.py
│   │
│   ├── management/
│   │   └── commands/
│   │       └── train_model.py
│   │
│   └── templates/
│       └── predictor/
│           ├── index.html
│           ├── result.html
│           └── model_error.html
│
├── model/
│   └── model.pkl
│
└── Data/
    └── WA_Fn-UseC_-HR-Employee-Attrition.csv
```

## Technologies Used

* **Python 3.x**
* **Django 5**
* **pandas**
* **scikit-learn**
* **joblib**
* **Bootstrap 5**
* **Chart.js**

## Machine Learning Model

The application uses a **Random Forest Classifier** trained on employee-related attributes.

### Selected Features

1. Age
2. Monthly Income
3. Job Role
4. OverTime
5. Distance From Home
6. Job Satisfaction
7. Work Life Balance
8. Total Working Years

### Model Output

The trained model is stored as:

```text
model/model.pkl
```

The saved model contains:

* Trained Random Forest model
* Label encoders
* Selected feature names
* Feature importance values
* scikit-learn version used during training

## How to Run on Windows

### 1. Clone or Download the Project

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

Navigate into the project folder:

```bash
cd employee_attrition_django
```

### 2. Create a Virtual Environment

Open **Command Prompt** or the **VS Code terminal** inside the project folder and run:

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

On Windows:

```bash
venv\Scripts\activate
```

After activation, you should see `(venv)` in your terminal.

### 4. Install Dependencies

Install all required Python packages:

```bash
pip install -r requirements.txt
```

### 5. Add the Dataset

Make sure the employee attrition dataset is placed inside the `Data` folder:

```text
Data/
└── WA_Fn-UseC_-HR-Employee-Attrition.csv
```

The dataset is required for training the machine learning model.

### 6. Train the Machine Learning Model

Run the Django management command:

```bash
python manage.py train_model
```

This will train the Random Forest Classifier and generate:

```text
model/model.pkl
```

The model should be trained again whenever setting up the project in a new environment.

### 7. Run Django Migrations

Run:

```bash
python manage.py migrate
```

The application does not require a database for employee prediction, but Django's built-in components require the initial migrations.

### 8. Start the Development Server

Run:

```bash
python manage.py runserver
```

You should see a message similar to:

```text
Starting development server at http://127.0.0.1:8000/
```

### 9. Open the Application

Open your browser and visit:

```text
http://127.0.0.1:8000/
```

You can now enter employee details and generate an attrition prediction.

## Model Training and Compatibility

The trained model is generated locally using the version of **scikit-learn** installed in the current environment.

The project intentionally generates a fresh `model.pkl` rather than relying on a previously trained pickle file. This helps avoid compatibility problems that can occur when loading scikit-learn models created using different library versions.

Therefore, when setting up the project for the first time:

```bash
python manage.py train_model
```

should be run before starting the application.

## Prediction Dashboard

The result dashboard provides:

* **Attrition Prediction** — whether the employee is likely to leave.
* **Attrition Probability** — probability represented using a donut chart.
* **Feature Importance** — relative importance of the selected features.
* **Top 3 Influencing Factors** — the most important factors contributing to the prediction.

## Important Notes

* The CSV dataset must be present in the `Data/` folder before running model training.
* `model/model.pkl` is generated automatically by the `train_model` command.
* Job Role and OverTime options are populated using the label encoders generated during model training.
* The project is configured for local development.
* `DEBUG = True` and the development `SECRET_KEY` should be changed before deploying the application to production.

## License

This project is intended for educational and portfolio purposes.
