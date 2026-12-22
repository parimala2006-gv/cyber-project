"""Load NSL-KDD and map attack names to intrusion and risk labels."""
import numpy as np
import pandas as pd

GROUPS = {
    1: "satan ipsweep nmap portsweep mscan saint",                      # Probe -> Medium
    2: "back land neptune pod smurf teardrop apache2 udpstorm processtable mailbomb worm",  # DoS -> High
    3: "guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop "
       "snmpguess snmpgetattack httptunnel sendmail named "            # R2L -> Critical
       "buffer_overflow loadmodule rootkit perl sqlattack xterm ps",   # U2R -> Critical
}
RISK = {"normal": 0, **{name: level for level, names in GROUPS.items() for name in names.split()}}
RISK_NAMES = ["Low", "Medium", "High", "Critical"]

def read(path):
    df = pd.read_csv(path, header=None, sep=r"[,\s]+", engine="python")
    X = df.iloc[:, :41].copy()
    y = df[41].map(RISK)
    if y.isna().any():
        raise ValueError(f"Unknown attack names: {set(df[41][y.isna()])}")
    return X, y.astype(int).to_numpy()

def fit_scaler(X):
    cats = {c: {v: i for i, v in enumerate(sorted(X[c].unique()))} for c in (1, 2, 3)}
    num = encode(X, cats)
    return {"cats": cats, "min": num.min(0), "max": num.max(0)}

def encode(X, cats):
    X = X.copy()
    for c, table in cats.items():
        X[c] = X[c].map(table).fillna(-1)
    return X.to_numpy(dtype=np.float32)

def transform(X, s):
    span = np.where(s["max"] > s["min"], s["max"] - s["min"], 1)
    return ((encode(X, s["cats"]) - s["min"]) / span).astype(np.float32)
