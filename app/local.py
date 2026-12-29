"""Same-origin UI and API for local use. The Docker API stays independent."""

from pathlib import Path

from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse
from starlette.staticfiles import StaticFiles

from app.main import app

dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if not (dist / "index.html").is_file():
    raise RuntimeError("Run npm run build in frontend/ before launching Repolytix.")

app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


app.state.desktop = True


@app.middleware("http")
async def restrict_browser_origin(request, call_next):
    origin = request.headers.get("origin")
    if origin and origin != str(request.base_url).rstrip("/"):
        return JSONResponse({"detail": "Use the local Repolytix window."}, status_code=403)
    return await call_next(request)


@app.get("/_local/ready", include_in_schema=False)
def local_ready():
    return {"application": "Repolytix"}


# Register the static mount last so it cannot shadow API routes.
app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
