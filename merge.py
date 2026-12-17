import json
users = []
for f in ["train.json", "dev.json", "test.json"]:
    for u in json.load(open(f, encoding="utf-8")):
        users.append({"ID": u["ID"], "profile": u["profile"], "label": u["label"]})
json.dump(users, open("twibot20_labeled.json", "w"))