"""核對隨附檔案，或連結原專案已下載的模型和測試資料。只需 Python 標準庫。"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = json.loads((ROOT / "assets.json").read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(entries):
    errors = []
    for name, digest in entries.items():
        path = ROOT / name
        if not path.is_file():
            errors.append(f"找不到 {name}")
        elif sha256(path) != digest:
            errors.append(f"SHA-256 不符 {name}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"SHA-256 通過，共 {len(entries)} 個檔案。", flush=True)


def link_local(project):
    project = project.resolve(strict=True)
    if project == ROOT:
        raise SystemExit("--local 請指定原 AICUP_2026_Solar 專案目錄。")
    links = {name: project / name for name in ASSETS["public"]}
    for name, path in links.items():
        if not path.is_file() and path.suffix == ".pth":
            links[name] = Path.home() / ".cache/torch/hub/checkpoints" / path.name
    links["data/test"] = project / "data/test"
    deps = "third_party/localization_deps"
    if (project / deps).is_dir():
        links[deps] = project / deps
    for name, source in links.items():
        target = ROOT / name
        if target.exists() or target.is_symlink():
            if target.resolve() != source.resolve():
                raise SystemExit(f"已有其他檔案或連結，保留原狀 {target}")
        elif not source.exists():
            raise SystemExit(f"缺少 {source}，請依 README 另行準備。")
    for name, source in links.items():
        target = ROOT / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source, target_is_directory=source.is_dir())
            print(f"{name} -> {source}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="連結本機原專案的測試影像、公開模型與現有相依套件")
    parser.add_argument("--public", action="store_true", help="同時核對 3 個另行取得的模型")
    opts = parser.parse_args()
    verify(ASSETS["bundled"])
    if opts.local:
        link_local(opts.local)
    if opts.public or opts.local:
        verify(ASSETS["public"])
