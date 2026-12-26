import json
import os

def save_chat(username, question, answer):
    filepath = f"history_{username}.json"
    with open(filepath, "a") as f:
        f.write(json.dumps({"q": question, "a": answer}) + "\n")

def load_history(username):
    filepath = f"history_{username}.json"
    if not os.path.exists(filepath):
        return []
    with open(filepath, "r") as f:
        return [json.loads(line) for line in f]
