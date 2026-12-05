# AI-Based Disease Prediction System

Predicts possible conditions from user-selected symptoms.

## Built with
Python, Flask, scikit-learn (Bernoulli Naive Bayes)

## How it works
Select symptoms -> Flask sends them to the model -> top 3 conditions are shown

## How to run
1. Install: `py -m pip install flask scikit-learn`
2. Run: `py app.py`
3. Open: http://127.0.0.1:5000

## Limitations
This is a student demo trained on a very small, made-up dataset covering
5 conditions. It is not medically validated and must not be used for diagnosis.