"""Same API and public files as the isolated Vercel project."""

from fastapi.staticfiles import StaticFiles

from web.api.lab import ROOT, app

app.mount("/", StaticFiles(directory=ROOT / "public", html=True), name="public")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
