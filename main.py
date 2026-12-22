import argparse, getpass, pickle, sys
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
import auth, data
from dbo import dbo
from model import RNNNet

torch.manual_seed(42)

def false_positive_rate(y, p):
    cm = confusion_matrix(y, p)
    fp = cm.sum(0) - cm.diagonal()
    tn = cm.sum() - cm.sum(1) - fp
    return float(np.mean(fp / np.maximum(fp + tn, 1)))

def report(name, y, p):
    kw = dict(average="macro", zero_division=0)
    print(f"{name:10s} acc={accuracy_score(y,p):.4f} precision={precision_score(y,p,**kw):.4f} "
          f"recall={recall_score(y,p,**kw):.4f} f1={f1_score(y,p,**kw):.4f} FPR={false_positive_rate(y,p):.4f}")

@torch.no_grad()
def predict(model, X):
    return torch.cat([model(b) for b in X.split(2048)]).argmax(1).numpy()

def train_task(X, y, classes, epochs):
    Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    Xtr, Xval, ytr = torch.tensor(Xtr), torch.tensor(Xval), torch.tensor(ytr)
    model = RNNNet(classes)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    counts = torch.bincount(ytr, minlength=classes).float()
    loss_fn = torch.nn.CrossEntropyLoss(weight=(counts.sum() / counts).sqrt())
    for ep in range(epochs):
        for idx in torch.randperm(len(Xtr)).split(256):
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        print(f"  epoch {ep+1}/{epochs} loss={loss.item():.4f}")
    report("RNN (val)", yval, predict(model, Xval))

    # DBO tunes the output-layer weights using VALIDATION data only
    with torch.no_grad():
        H = torch.cat([model.features(b) for b in Xval.split(2048)])
        W = model.out.weight.clone()

    def fitness(v):
        m = torch.tensor(v, dtype=torch.float32).reshape(W.shape)
        with torch.no_grad():
            p = (H @ (W * m).T + model.out.bias).argmax(1).numpy()
        acc = accuracy_score(yval, p)
        prec = precision_score(yval, p, average="macro", zero_division=0)
        return (1 - acc) + (1 - prec) + false_positive_rate(yval, p)

    best = dbo(fitness, W.numel())
    with torch.no_grad():
        model.out.weight.copy_(W * torch.tensor(best, dtype=torch.float32).reshape(W.shape))
    report("WRNN (val)", yval, predict(model, Xval))
    return model

def train(args):
    Xtr_raw, risk_tr = data.read("data/KDDTrain+.txt")
    Xte_raw, risk_te = data.read("data/KDDTest+.txt")
    scaler = data.fit_scaler(Xtr_raw)
    Xtr, Xte = data.transform(Xtr_raw, scaler), data.transform(Xte_raw, scaler)
    for name, ytr, yte, n in [("intrusion", (risk_tr > 0).astype(int), (risk_te > 0).astype(int), 2),
                              ("risk", risk_tr, risk_te, 4)]:
        print(f"\n=== {name} ===")
        model = train_task(Xtr, ytr, n, args.epochs)
        report("TEST", yte, predict(model, torch.tensor(Xte)))
        print(confusion_matrix(yte, predict(model, torch.tensor(Xte))))
        torch.save(model.state_dict(), f"{name}.pt")
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

def run(args):
    user = input("Username: ")
    if not auth.login(user, getpass.getpass()):
        sys.exit("Authentication FAILED. Access denied.")
    print("Authentication OK")
    X, _ = data.read("data/KDDTest+.txt")
    if not 0 <= args.row < len(X):
        sys.exit(f"--row must be 0 to {len(X)-1}")
    with open("scaler.pkl", "rb") as f:
        x = torch.tensor(data.transform(X.iloc[[args.row]], pickle.load(f)))
    models = {}
    for name, n in [("intrusion", 2), ("risk", 4)]:
        models[name] = RNNNet(n)
        models[name].load_state_dict(torch.load(f"{name}.pt"))
    intrusion = predict(models["intrusion"], x)[0]
    print("Intrusion detected" if intrusion else "No intrusion")
    print("Risk level:", data.RISK_NAMES[predict(models["risk"], x)[0]])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    sub.add_parser("train").add_argument("--epochs", type=int, default=15)
    sub.add_parser("predict").add_argument("--row", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "register":
        try:
            auth.register(input("New username: "), getpass.getpass("New password (8+ chars): "))
            print("Registered")
        except ValueError as e:
            sys.exit(str(e))
    elif args.cmd == "train":
        train(args)
    else:
        run(args)
