"""User authentication with salted password hashes (PBKDF2)."""
import hashlib, hmac, json, os, secrets, uuid

DB = "users.json"

def _load():
    if not os.path.exists(DB):
        return {}
    with open(DB) as f:
        return json.load(f)

def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600_000).hex()

def register(username, password):
    users = _load()
    if not username or len(password) < 8:
        raise ValueError("Username required and password must be 8+ characters")
    if username in users:
        raise ValueError("User already exists")
    salt = secrets.token_hex(16)
    users[username] = {"id": str(uuid.uuid4()), "salt": salt, "hash": _hash(password, salt)}
    with open(DB, "w") as f:
        json.dump(users, f, indent=2)

def login(username, password):
    u = _load().get(username)
    return bool(u) and hmac.compare_digest(u["hash"], _hash(password, u["salt"]))
