import json

class JSONLWriter:
    def __init__(self, path: str):
        self.f = open(path, "w", encoding="utf-8")
    def write(self, obj: dict):
        if obj.get("content", "").strip():
            self.f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    def close(self):
        self.f.close()
