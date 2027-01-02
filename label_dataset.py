"""Локальная разметка кропов. Запуск: python label_dataset.py"""
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from threading import Lock

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent
SPECIAL = {"@unknown": "labeled_dataset/Неизвестный", "@reject": "rejected"}


class Edit(BaseModel):
    revision: int
    keys: list[str]
    label: str | None


class Revision(BaseModel):
    revision: int


def create_app(dataset: Path):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    ready = dataset / "ready_dataset"
    originals = dataset / "ai-dataset"
    labels = dataset / "labels.json"
    lock = Lock()
    files = {}
    names = []

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        origin = request.headers.get("origin")
        if (origin and origin != str(request.base_url).rstrip("/")) or (
            request.method == "POST" and request.headers.get("x-labeler") != "1"
        ):
            return Response(status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def scan():
        nonlocal files, names
        names = sorted(p.name for p in originals.iterdir()
                       if p.is_dir() and not p.is_symlink() and not p.name.startswith("."))
        files = {p.relative_to(ready).as_posix(): p for p in sorted(ready.glob("*/*.png"))
                 if p.is_file() and not p.is_symlink() and not p.parent.is_symlink()}

    def original(key):
        path = files[key]
        name = re.sub(r"__\d+\.png$", "", path.name)
        parent = originals / path.parent.name
        src = parent / name
        if not parent.is_symlink() and not src.is_symlink() and src.is_file():
            return src

    def read(revision=None):
        state = json.loads(labels.read_text("utf-8")) if labels.exists() else {
            "revision": 0, "labels": {}, "history": []
        }
        if revision is not None and revision != state["revision"]:
            raise HTTPException(409, "Разметка изменилась в другой вкладке. Обновите список.")
        return state

    def save(state):
        state["revision"] += 1
        tmp = labels.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(labels)
        return state

    @app.get("/")
    def index():
        return FileResponse(ROOT / "labeling/index.html")

    @app.get("/api/list")
    def listing():
        with lock:
            scan()
            items = [{"key": k, "original": original(k) is not None} for k in files]
            return dict(items=items, names=names, **read())

    @app.get("/api/image")
    def image(key: str, full: bool = False):
        with lock:
            if key not in files:
                raise HTTPException(404)
            path = original(key) if full else files[key]
            if not path or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
                raise HTTPException(404)
            return FileResponse(path)

    @app.post("/api/edit")
    def edit(change: Edit):
        with lock:
            state = read(change.revision)
            if not change.keys or not all(k in files for k in change.keys):
                raise HTTPException(400, "Кроп не найден. Обновите список.")
            if change.label not in [None, *names, *SPECIAL]:
                raise HTTPException(400, "Неизвестная метка")
            previous = {k: state["labels"].get(k) for k in change.keys
                        if state["labels"].get(k) != change.label}
            if not previous:
                return state
            state["history"] = state["history"][-99:] + [previous]
            for k in previous:
                if change.label is None:
                    state["labels"].pop(k, None)
                else:
                    state["labels"][k] = change.label
            return save(state)

    @app.post("/api/undo")
    def undo(change: Revision):
        with lock:
            state = read(change.revision)
            if state["history"]:
                for k, value in state["history"].pop().items():
                    if value is None:
                        state["labels"].pop(k, None)
                    else:
                        state["labels"][k] = value
                save(state)
            return state

    @app.post("/api/export")
    def export(change: Revision):
        with lock:
            state = read(change.revision)
            chosen = state["labels"]
            if not chosen:
                raise HTTPException(400, "Сначала разметьте хотя бы один кроп.")
            if any(k not in files or v not in [*names, *SPECIAL] for k, v in chosen.items()):
                raise HTTPException(409, "Состав датасета изменился. Проверьте labels.json.")
            folder = dataset / "exports" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            temp = folder.with_suffix(".partial")
            temp.mkdir(parents=True)
            for i, (key, label) in enumerate(sorted(chosen.items()), 1):
                dest = temp / SPECIAL[label] if label in SPECIAL else temp / "labeled_dataset" / label
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(files[key], dest / f"{i:06d}.png")
            shutil.copyfile(labels, temp / "labels.json")
            temp.rename(folder)
            return {"path": str(folder.relative_to(dataset.parent)), "count": len(chosen)}

    return app


if __name__ == "__main__":
    uvicorn.run(create_app(ROOT / "dataset"), host="127.0.0.1", port=8000)
