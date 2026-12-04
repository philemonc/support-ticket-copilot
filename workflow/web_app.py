"""Entry point for the workflow container: the workflow API plus the web UI.

The UI is a static single page (ui/index.html, app.js, styles.css) that talks to the same API, so it is mounted
on the existing FastAPI app rather than run as a separate service.
"""

from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from workflow_api import app

UI_DIR = Path(__file__).resolve().parent / "ui"
NO_CACHE = {"Cache-Control": "no-store"}  # always serve the current UI after a rebuild


class UncachedStaticFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers.update(NO_CACHE)
        return response


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(UI_DIR / "index.html", headers=NO_CACHE)


app.mount("/static", UncachedStaticFiles(directory=UI_DIR), name="static")
