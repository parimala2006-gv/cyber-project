"""Demo website for the project. Run: python app.py  then open http://127.0.0.1:5000"""
import os, pickle, secrets
import torch
from flask import Flask, request, session, redirect, render_template_string
import auth, data
from model import RNNNet

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

for f in ("scaler.pkl", "intrusion.pt", "risk.pt"):
    if not os.path.exists(f):
        raise SystemExit(f"{f} not found. Run 'python main.py train' first.")

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
X, y = data.read("data/KDDTest+.txt")

def load(name, classes):
    m = RNNNet(classes)
    m.load_state_dict(torch.load(f"{name}.pt"))
    return m.eval()

intrusion_model, risk_model = load("intrusion", 2), load("risk", 4)

PAGE = """<!doctype html>
<title>Cyber Security System</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:Arial;background:#0f172a;color:#e2e8f0;margin:0;padding:20px}
 main{max-width:520px;margin:40px auto;background:#1e293b;padding:28px;border-radius:12px}
 input,button{width:100%;box-sizing:border-box;padding:11px;margin:6px 0;border-radius:6px;border:0}
 button{background:#2563eb;color:white;cursor:pointer} a{color:#93c5fd} td{padding:6px 14px 6px 0}
</style>
<main>
<h2>Cyber Security System</h2>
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
 <form method="post">
  <input name="row" type="number" min="0" max="{{ last }}" placeholder="Record number (0 to {{ last }})" required>
  <button name="action" value="check">Check record</button>
 </form>
 {% if result %}
 <table>{% for k, v in result %}<tr><td>{{ k }}</td><td><b>{{ v }}</b></td></tr>{% endfor %}</table>
 {% endif %}
{% endif %}
</main>"""

@app.route("/", methods=["GET", "POST"])
def home():
    message, result = "", None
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
        elif action == "check" and "user" in session:
            row = request.form.get("row", type=int)
            if row is None or not 0 <= row < len(X):
                message = "Invalid record number"
            else:
                x = torch.tensor(data.transform(X.iloc[[row]], scaler))
                with torch.no_grad():
                    attack = intrusion_model(x).argmax(1).item()
                    risk = risk_model(x).argmax(1).item()
                result = [("Record", row),
                          ("Intrusion", "Detected" if attack else "Not detected"),
                          ("Predicted risk", data.RISK_NAMES[risk]),
                          ("Actual risk in dataset", data.RISK_NAMES[y[row]])]
    return render_template_string(PAGE, user=session.get("user"), message=message,
                                  result=result, last=len(X) - 1)

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

if __name__ == "__main__":
    app.run(debug=False)
