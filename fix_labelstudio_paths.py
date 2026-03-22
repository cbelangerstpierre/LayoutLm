# fix_labelstudio_paths.py
import json
from pathlib import Path

LABELSTUDIO_FILES = [
    "data/labelstudio/canadavie/label-canadavie.json",
    "data/labelstudio/empirevie/label-empirevie.json",
    "data/labelstudio/manuvie/label-manuvie.json",
    "data/labelstudio/rbc/label-rbc.json",
]

for file in LABELSTUDIO_FILES:
    path = Path(file)
    if not path.exists():
        print(f"NOT FOUND: {file}")
        continue

    tasks = json.loads(path.read_text(encoding="utf-8"))

    for task in tasks:
        img = task["data"]["image"]
        abs_path = Path(img).resolve()
        # use forward slashes explicitly, no double wrapping
        forward = abs_path.as_posix()
        rel = Path(img).resolve().relative_to(Path("C:/Users/cedri/Documents/Prog/Insurance/LayoutLm/pages").resolve())
        task["data"]["image"] = f"http://localhost:8081/{rel.as_posix()}"

    path.write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    print(f"Fixed: {file}")

print("\nDone")