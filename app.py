"""Website: upload or paste NSL-KDD records and get a risk score and level."""
import io, os, pickle, random, secrets
from collections import Counter
import pandas as pd
import torch
from flask import Flask, request, session, redirect, render_template_string
import auth, data
from model import RNNNet

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
LIMIT = 1000   # rows per upload (keeps the free server responsive)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

def load(name, classes):
    m = RNNNet(classes)
    m.load_state_dict(torch.load(f"{name}.pt"))
    return m.eval()

intrusion_model, risk_model = load("intrusion", 2), load("risk", 4)

# score ranges: Low 0-20, Medium 20-30, High 30-40, Critical 40-100
BANDS = {0: (0, 20), 1: (20, 30), 2: (30, 40), 3: (40, 100)}

def score_of(level, confidence):
    low, high = BANDS[level]
    if level == 0:                      # a surer "Low" gives a smaller score
        return round((1 - confidence) * high, 1)
    return round(low + confidence * (high - low), 1)

def predict_text(text):
    df = pd.read_csv(io.StringIO(text.strip()), header=None, sep=r"[,\s]+",
                     engine="python", nrows=LIMIT)
    if df.shape[1] < 41:
        raise ValueError("Each row needs at least 41 values (NSL-KDD format)")
    X = df.iloc[:, :41]
    if X.isna().any().any():
        raise ValueError("Some values are missing")
    x = torch.tensor(data.transform(X, scaler))
    rows = []
    with torch.no_grad():
        for batch in x.split(256):
            attacks = intrusion_model(batch).argmax(1).tolist()
            conf, level = risk_model(batch).softmax(1).max(1)
            for a, c, l in zip(attacks, conf.tolist(), level.tolist()):
                rows.append((len(rows) + 1, "Yes" if a else "No",
                             score_of(l, c), data.RISK_NAMES[l]))
    return rows

PAGE = """<!doctype html>
<title>Cyber Security System</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:Arial;background:#0f172a;color:#e2e8f0;margin:0;padding:20px}
 main{max-width:640px;margin:30px auto;background:#1e293b;padding:28px;border-radius:12px}
 input,textarea,button{width:100%;box-sizing:border-box;padding:11px;margin:6px 0;border-radius:6px;border:0}
 button{background:#2563eb;color:white;cursor:pointer} a{color:#93c5fd}
 table{width:100%;border-collapse:collapse} td,th{padding:6px;border-bottom:1px solid #334155;text-align:left}
 .Low{color:#4ade80}.Medium{color:#facc15}.High{color:#fb923c}.Critical{color:#f87171}
</style>
<main>
<h2>Cyber Security Risk Prediction</h2>
<p>{{ message }}</p>
{% if not user %}
 <form method="post">
  <input name="username" placeholder="Username" required>
  <input name="password" type="password" placeholder="Password (8+ characters)" required>
  <button name="action" value="login">Login</button>
  <button name="action" value="register">Register</button>
 </form>
{% else %}
 <p>Logged in as <b>{{ user }}</b> | <a href="/logout">Logout</a></p>
 <p><a href="/live">Live monitoring (simulation)</a></p>
 <p>Score: 0-20 Low, 20-30 Medium, 30-40 High, 40-100 Critical</p>
 <form method="post" enctype="multipart/form-data">
  <label>Upload a file (predicts automatically)</label>
  <input type="file" name="file" accept=".txt,.csv,.xlsx" onchange="this.form.submit()">
  <textarea name="text" rows="4" placeholder="Or paste records here"></textarea>
  <button>Predict</button>
 </form>
 {% if rows %}
 <h3>{{ rows|length }} records checked</h3>
 <p>{% for name, n in summary.items() %}<b class="{{ name }}">{{ name }}: {{ n }}</b> &nbsp; {% endfor %}</p>
 <p>Highest risk score: <b>{{ top }}</b></p>
 <table><tr><th>Record</th><th>Intrusion</th><th>Risk score</th><th>Level</th></tr>
 {% for r in rows %}<tr><td>{{ r[0] }}</td><td>{{ r[1] }}</td><td>{{ r[2] }}</td><td class="{{ r[3] }}">{{ r[3] }}</td></tr>{% endfor %}
 </table>
 {% endif %}
{% endif %}
</main>"""

@app.route("/", methods=["GET", "POST"])
def home():
    message, rows = "", []
    if request.method == "POST":
        action = request.form.get("action")
        if action in ("login", "register"):
            name, pw = request.form["username"].strip(), request.form["password"]
            if action == "register":
                try:
                    auth.register(name, pw)
                    message = "Registered. Now click Login."
                except ValueError as e:
                    message = str(e)
            elif auth.login(name, pw):
                session["user"] = name
            else:
                message = "Authentication failed"
        elif "user" in session:
            try:
                up = request.files.get("file")
                if up and up.filename.lower().endswith(".xlsx"):
                    sheet = pd.read_excel(io.BytesIO(up.read()), header=None, nrows=LIMIT)
                    text = sheet.to_csv(index=False, header=False)
                elif up and up.filename:
                    text = up.read().decode("utf-8-sig")
                else:
                    text = request.form.get("text", "")
                if not text.strip():
                    raise ValueError("Choose a file or paste records")
                rows = predict_text(text)
            except Exception as e:
                message = f"Could not read the data: {e}"
    return render_template_string(PAGE, user=session.get("user"), message=message, rows=rows,
                                  summary=Counter(r[3] for r in rows),
                                  top=max((r[2] for r in rows), default=0))

LIVE = """<!doctype html><title>Live monitoring</title>
<body style="font-family:Arial;background:#0f172a;color:#e2e8f0;padding:20px">
<h2>Live monitoring (simulation using test records)</h2><p><a href="/" style="color:#93c5fd">Back</a></p>
<table cellpadding="6"><thead><tr><th>Time</th><th>Intrusion</th><th>Score</th><th>Level</th></tr></thead><tbody id="t"></tbody></table>
<script>
setInterval(async () => {
  const r = await fetch("/next"); if (!r.ok) return;
  const d = await r.json(), tr = document.createElement("tr");
  for (const v of [new Date().toLocaleTimeString(), d.intrusion, d.score, d.level]) tr.insertCell().textContent = v;
  t.prepend(tr); if (t.rows.length > 15) t.lastChild.remove();
}, 2000);
</script>"""

@app.route("/live")
def live():
    return LIVE if "user" in session else redirect("/")

@app.route("/next")
def next_record():
    if "user" not in session:
        return {}, 401
    with open("data/KDDTest+.txt") as f:
        line = random.choice(f.readlines())
    _, attack, score, level = predict_text(line)[0]
    return {"intrusion": attack, "score": score, "level": level}

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

if __name__ == "__main__":
    app.run(debug=False)
