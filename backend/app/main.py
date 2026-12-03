import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from . import services
from .report import router as report_router
from .schemas import ChatRequest, ChatResponse, ScreenRequest, ScreenResponse

ROOT = Path(__file__).resolve().parents[2]
PDF_DIR = ROOT / "rag" / "data" / "pdf"
load_dotenv(ROOT / ".env")
load_dotenv(ROOT / "rag" / ".env")


def create_app(screen=services.screen, chat=None):
    chat = services.ChatService() if chat is None else chat
    app = FastAPI(
        title="CarbonScope",
        description="Karnataka land pre-screening and CCTS document search. "
                    "Official validation is a separate process.",
    )
    origins = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    app.include_router(report_router)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin.strip() for origin in origins.split(",") if origin.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/health")
    def health():
        """Check that the API process is serving requests."""
        return {"status": "ok"}

    @app.post("/screen", response_model=ScreenResponse)
    def screen_parcel(request: ScreenRequest):
        return screen(request)

    @app.post("/chat", response_model=ChatResponse)
    def ask_question(request: ChatRequest):
        return chat(request)

    @app.post("/worldcover")
    def worldcover(request: ScreenRequest):
        from .worldcover import analyse
        return analyse(request.geojson)

    @app.post("/observations")
    def observe_parcel(request: ScreenRequest):
        from .observations import observe
        return observe(request.geojson)

    @app.post("/climate")
    def climate_context(request: ScreenRequest):
        from .climate import rainfall
        return rainfall(request.geojson)

    @app.get("/documents/{filename}", response_class=FileResponse,
             responses={200: {"content": {"application/pdf": {}}}})
    def open_document(filename: str):
        """Open the original PDF for a chat citation."""
        for path in PDF_DIR.glob("*.pdf"):
            if path.name == filename and path.is_file() and path.resolve().parent == PDF_DIR:
                return FileResponse(path, media_type="application/pdf")
        raise HTTPException(404, "Unknown source document.")

    return app


app = create_app()
