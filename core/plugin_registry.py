import json
from pathlib import Path


def discover_branches(base_dir: Path) -> list[dict]:
    branches_root = Path(base_dir) / "branches"
    found = []
    if not branches_root.exists():
        return found
    for folder in sorted(branches_root.iterdir()):
        if not folder.is_dir() or folder.name.startswith("__"):
            continue
        manifest_path = folder / "manifest.json"
        if manifest_path.exists():
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            meta = {
                "id": folder.name,
                "title": folder.name,
                "description": "Ветка инициализирована (плагины ожидают подключения)",
                "entry_script": "",
                "status": "ready_empty"
            }
        meta["path"] = str(folder)
        found.append(meta)
    return found