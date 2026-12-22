# Cyber security framework: authentication, intrusion detection, risk prediction

## Run
1. Install Python 3.10+.
2. `python -m venv venv`, then activate: `venv\Scripts\activate` (Windows) or `source venv/bin/activate` (Linux/Mac)
3. `pip install -r requirements.txt`
4. Download NSL-KDD (https://www.unb.ca/cic/datasets/nsl.html). Put `KDDTrain+.txt` and `KDDTest+.txt` in `data/`.
5. `python main.py register`
6. `python main.py train`
7. `python main.py predict --row 0`

## Differences from the paper
- Authentication uses salted password hashing, not the WRNN (NSL-KDD has no user data).
- Only NSL-KDD is used.
- Risk levels are our own definition: Normal=Low, Probe=Medium, DoS=High, R2L/U2R=Critical.
- DBO is simplified, scales the output-layer weights by 0.5-1.5, and uses validation data only.
