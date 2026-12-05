"""AI-Based Disease Prediction System (student demo, not medical advice)."""
from flask import Flask, request, render_template_string
from sklearn.naive_bayes import BernoulliNB

# Small hand-made training data: each row is one example of a condition.
DATA = {
    "Common Cold": ["sneezing, runny nose, sore throat",
                    "runny nose, cough, sneezing",
                    "sore throat, runny nose, cough"],
    "Flu": ["fever, body ache, tiredness, cough",
            "fever, headache, body ache",
            "fever, tiredness, cough, sore throat"],
    "Allergy": ["sneezing, itchy eyes, runny nose",
                "itchy eyes, sneezing",
                "itchy eyes, skin rash, sneezing"],
    "Migraine": ["headache, nausea, light sensitivity",
                 "headache, light sensitivity",
                 "headache, nausea, tiredness"],
    "Stomach Infection": ["nausea, vomiting, diarrhea",
                          "stomach pain, diarrhea, fever",
                          "vomiting, stomach pain, nausea"],
}

rows = [(set(text.split(", ")), disease)
        for disease, examples in DATA.items() for text in examples]
SYMPTOMS = sorted(set().union(*(found for found, _ in rows)))


def encode(chosen):
    return [int(s in chosen) for s in SYMPTOMS]


model = BernoulliNB()
model.fit([encode(found) for found, _ in rows], [disease for _, disease in rows])


def predict(chosen):
    """Return the 3 closest conditions with their model scores."""
    scores = model.predict_proba([encode(chosen)])[0]
    ranked = sorted(zip(model.classes_, scores), key=lambda x: x[1], reverse=True)
    return ranked[:3]


PAGE = """
<!doctype html>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Disease Prediction System</title>
<body style="font-family: Arial; max-width: 500px; margin: auto; padding: 16px">
<h2>AI-Based Disease Prediction System</h2>
<p>Select at least 2 symptoms.</p>
<form method="post">
  {% for s in symptoms %}
    <label><input type="checkbox" name="symptom" value="{{ s }}"
      {% if s in chosen %}checked{% endif %}> {{ s.title() }}</label><br>
  {% endfor %}
  <br><button>Predict</button>
</form>
{% if message %}<p style="color: red">{{ message }}</p>{% endif %}
{% if results %}
  <h3>Possible conditions</h3>
  <ol>
  {% for name, score in results %}
    <li>{{ name }} (model score {{ "%.0f"|format(score * 100) }}%)</li>
  {% endfor %}
  </ol>
{% endif %}
<p><small>Student demo trained on made-up sample data. It is not a diagnosis.
See a doctor about health concerns, and get emergency help for severe symptoms.</small></p>
"""

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():
    chosen, results, message = [], None, None
    if request.method == "POST":
        chosen = [s for s in request.form.getlist("symptom") if s in SYMPTOMS]
        if len(chosen) < 2:
            message = "Please select at least 2 symptoms."
        else:
            results = predict(chosen)
    return render_template_string(PAGE, symptoms=SYMPTOMS, chosen=chosen,
                                  results=results, message=message)


if __name__ == "__main__":
    app.run(debug=False)
