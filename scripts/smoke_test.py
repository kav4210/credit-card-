"""Post one all-zeros transaction to the Lambda container (running locally via the
AWS Runtime Interface Emulator that ships in the base image) and check the response."""
import json
import sys
import urllib.request

URL = "http://localhost:9000/2015-03-31/functions/function/invocations"
meta = json.load(open("artifacts/threshold.json"))
event = {"features": {f: 0.0 for f in meta["features"]}}

req = urllib.request.Request(URL, data=json.dumps(event).encode(), method="POST")
with urllib.request.urlopen(req, timeout=60) as r:
    res = json.load(r)

body = json.loads(res["body"])
assert res["statusCode"] == 200, res
assert 0.0 <= body["fraud_probability"] <= 1.0, body
assert isinstance(body["flagged"], bool), body
print("smoke test passed:", body)
