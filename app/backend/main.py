"""FastAPI server cho dashboard Predictive Maintenance.

Chạy (từ thư mục gốc project):
    python -m uvicorn app.backend.main:app --reload --port 8000
rồi mở http://localhost:8000

API chia 2 nhóm:
  /api/sim/*, /api/fleet, /api/engines/*  → điều khiển và đọc trạng thái mô phỏng (frontend dùng)
  /api/models, /api/predict               → điểm tích hợp model: gửi lịch sử sensor, nhận RUL
Tài liệu tự sinh: http://localhost:8000/docs
"""
from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))   # để import được package pm (src/pm) mà không cần pip install

import pandas as pd  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from pm.data import SENSORS  # noqa: E402

from .predictors import build_registry  # noqa: E402
from .simulator import Fleet  # noqa: E402

FRONTEND = ROOT / "app" / "frontend"


class SimState:
    """Trạng thái chạy/dừng và tốc độ của vòng lặp mô phỏng."""
    running = True
    speed = 2.0   # số tick (cycle) mỗi giây


state = SimState()
fleet: Fleet | None = None


async def sim_loop():
    # Vòng lặp nền: mỗi 1/speed giây tiến 1 tick. Chạy cùng event loop với API → không cần lock
    while True:
        if state.running and fleet is not None:
            try:
                fleet.step()
            except Exception as e:
                # Không để 1 tick lỗi giết vòng lặp: task nền chết thì mô phỏng đứng im mãi mà không báo gì.
                # In lỗi ra log (xem được trên server) rồi chạy tiếp tick sau.
                print(f"[sim_loop] tick {fleet.tick} lỗi: {e!r}", flush=True)
        await asyncio.sleep(1.0 / state.speed)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global fleet
    fleet = Fleet(build_registry())   # load/train model + nạp dữ liệu 1 lần khi server khởi động
    task = asyncio.create_task(sim_loop())
    yield
    task.cancel()


app = FastAPI(title="Predictive Maintenance Dashboard API", version="0.1.0", lifespan=lifespan)


# ------------------------------------------------------------------ schemas
class ControlIn(BaseModel):
    action: str = Field(..., description="start | pause | step | reset")
    speed: float | None = Field(None, ge=0.25, le=50, description="tick mỗi giây")
    fleet_size: int | None = Field(None, ge=1, le=40, description="chỉ dùng khi reset")
    seed: int | None = None


class PolicyIn(BaseModel):
    warning_rul: float | None = Field(None, ge=0)
    critical_rul: float | None = Field(None, ge=0)
    auto_maintain: bool | None = None
    cost_planned: float | None = Field(None, ge=0)
    cost_failure: float | None = Field(None, ge=0)
    downtime: int | None = Field(None, ge=1, le=100)


class ModelIn(BaseModel):
    model: str


class PredictIn(BaseModel):
    """Lịch sử sensor của 1 engine, mỗi phần tử là 1 cycle: {"cycle": 1, "s2": 642.3, ...}."""
    model: str | None = Field(None, description="bỏ trống = model đang chọn trên dashboard")
    history: list[dict[str, float]] = Field(..., min_length=1)


# ------------------------------------------------------------------ meta
@app.get("/api/health")
def health():
    return {"ok": True, "models": list(fleet.predictors)}


@app.get("/api/meta")
def meta():
    """Thông tin tĩnh: danh sách sensor, tên vật lý, mức khoẻ, chiều xuống cấp."""
    return {"sensors": SENSORS, "sensor_meta": fleet.sensor_meta, "rul_cap": 125}


# ------------------------------------------------------------------ simulation
@app.get("/api/sim/state")
def sim_state():
    return {"running": state.running, "speed": state.speed, "model": fleet.model,
            "policy": fleet.policy.__dict__, "kpis": fleet.kpis()}


@app.post("/api/sim/control")
def sim_control(body: ControlIn):
    if body.speed is not None:
        state.speed = body.speed
    if body.action == "start":
        state.running = True
    elif body.action == "pause":
        state.running = False
    elif body.action == "step":
        state.running = False
        fleet.step()
    elif body.action == "reset":
        fleet.reset(body.fleet_size or len(fleet.engines), body.seed if body.seed is not None else 42)
    elif body.action != "speed":
        raise HTTPException(400, f"unknown action {body.action}")
    return sim_state()


@app.post("/api/sim/policy")
def sim_policy(body: PolicyIn):
    for k, v in body.model_dump(exclude_none=True).items():
        setattr(fleet.policy, k, v)
    for e in fleet.engines:   # áp ngưỡng mới ngay lập tức cho mọi engine
        fleet._update_status(e)
    return sim_state()


@app.get("/api/fleet")
def get_fleet():
    """Snapshot toàn fleet: frontend gọi mỗi ~0.5–1 giây."""
    return {"tick": fleet.tick, "model": fleet.model, "kpis": fleet.kpis(),
            "engines": [fleet.engine_summary(e) for e in fleet.engines],
            "events": list(fleet.events)[:40]}


@app.get("/api/engines/{slot}")
def get_engine(slot: str):
    try:
        return fleet.engine_detail(fleet.get(slot))
    except KeyError:
        raise HTTPException(404, f"engine {slot} not found")


@app.post("/api/engines/{slot}/maintain")
def maintain(slot: str):
    try:
        return fleet.engine_summary(fleet.maintain(slot))
    except KeyError:
        raise HTTPException(404, f"engine {slot} not found")


@app.get("/api/events")
def events(limit: int = 100):
    return list(fleet.events)[:limit]


# ------------------------------------------------------------------ model integration
@app.get("/api/models")
def models():
    return {"active": fleet.model, "models": [p.info() for p in fleet.predictors.values()]}


@app.post("/api/models/active")
def set_active_model(body: ModelIn):
    try:
        fleet.set_model(body.model)
    except KeyError:
        raise HTTPException(404, f"model {body.model} not registered")
    return models()


@app.post("/api/predict")
def predict(body: PredictIn):
    """Dự đoán RUL cho 1 lịch sử sensor bất kỳ (không phụ thuộc mô phỏng).

    Đây là API để hệ thống khác (hoặc dữ liệu thật sau này) gọi vào model.
    """
    name = body.model or fleet.model
    p = fleet.predictors.get(name)
    if p is None:
        raise HTTPException(404, f"model {name} not registered")
    hist = pd.DataFrame(body.history)
    missing = [c for c in ["cycle", *SENSORS] if c not in hist.columns]
    if missing:
        raise HTTPException(422, f"history thiếu cột: {missing}")
    if len(hist) < p.min_history:
        raise HTTPException(422, f"model {name} cần ít nhất {p.min_history} cycle")
    hist = hist.sort_values("cycle").reset_index(drop=True)
    rul = p.predict(hist, {})
    pol = fleet.policy
    status = "critical" if rul <= pol.critical_rul else "warning" if rul <= pol.warning_rul else "ok"
    return {"model": name, "cycle": int(hist["cycle"].iloc[-1]), "pred_rul": rul, "status": status}


# ------------------------------------------------------------------ frontend
@app.middleware("http")
async def no_cache_frontend(request, call_next):
    # Không có header này, trình duyệt tự giữ app.js/charts.js cũ một lúc sau khi sửa code
    # → HTML mới nhưng JS cũ, giao diện thiếu phần mới. "no-cache" = vẫn lưu, nhưng mỗi lần dùng phải hỏi lại
    # server (ETag): file không đổi thì server trả 304, gần như không tốn gì.
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "no-cache"
    return response


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")
