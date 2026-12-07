import sys
import json
import argparse
import logging
from typing import Optional
from fastapi import FastAPI, BackgroundTasks, HTTPException, Query
from pydantic import BaseModel
import uvicorn

from config import Config
from cache import CacheService
from storage import DocumentStore
from nc_client import NextcloudClient
from services import DocumentSorterService, ProcessResponse

# Logging einrichten
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("main")

app = FastAPI(
    title="Nextcloud KI-Sorter",
    description="Automatisierte OCR-, Duplikat- und KI-basierte Einsortierung von PDF-Dokumenten in Nextcloud (Gemini, Ollama)",
    version="1.3.0"
)


class ProcessRequest(BaseModel):
    file_path: str
    user: Optional[str] = None


class ReindexRequest(BaseModel):
    user: Optional[str] = None


@app.get("/")
def health_check():
    store = DocumentStore.get_instance()
    cache = CacheService.get_instance()
    return {
        "status": "ok",
        "service": "Nextcloud KI-Sorter",
        "ai_provider": Config.AI_PROVIDER,
        "async_processing": Config.ASYNC_PROCESSING,
        "duplicate_check": Config.ENABLE_DUPLICATE_CHECK,
        "db_backend": store.backend,
        "indexed_documents": store.count_documents(),
        "redis_active": cache.is_redis_active,
    }


@app.post("/process", response_model=ProcessResponse)
def process_webhook(
    request: ProcessRequest,
    background_tasks: BackgroundTasks,
    sync: Optional[bool] = Query(default=None, description="True erzwingt synchrone Antwort statt Hintergrund-Task"),
):
    """Webhook Endpoint für Nextcloud Workflow External Scripts."""
    if not request.file_path.lower().endswith(".pdf"):
        return ProcessResponse(
            status="skipped",
            original_path=request.file_path,
            reasoning="Datei ist kein PDF"
        )

    clean_path = NextcloudClient.normalize_inbox_path(request.file_path, request.user)
    inbox = Config.INBOX_FOLDER.strip("/")

    if not clean_path.startswith(inbox):
        logger.info(f"Überspringe '{request.file_path}': Datei liegt nicht im Inbox-Ordner '{inbox}'")
        return ProcessResponse(
            status="skipped",
            original_path=request.file_path,
            reasoning=f"Datei liegt nicht im Inbox-Ordner '{inbox}'"
        )

    run_sync = (not Config.ASYNC_PROCESSING) if sync is None else sync
    if not run_sync:
        background_tasks.add_task(DocumentSorterService.process_document, clean_path, request.user)
        return ProcessResponse(
            status="queued",
            original_path=clean_path,
            reasoning="Verarbeitung im Hintergrund gestartet.",
        )

    result = DocumentSorterService.process_document(clean_path, request.user)
    if result.status == "error":
        raise HTTPException(status_code=500, detail=result.reasoning)
    return result


@app.post("/reindex")
def reindex_endpoint(
    background_tasks: BackgroundTasks,
    request: Optional[ReindexRequest] = None,
    sync: bool = Query(default=False, description="True wartet auf Abschluss der Re-Indizierung"),
):
    """Startet eine inkrementelle Indizierung bestehender PDFs unter TARGET_ROOT_FOLDER."""
    user = request.user if request else None
    if sync:
        summary = DocumentSorterService.reindex_documents(user=user)
        return {"status": "completed", **summary}

    background_tasks.add_task(DocumentSorterService.reindex_documents, user)
    return {"status": "queued", "message": f"Re-Indizierung für '{Config.TARGET_ROOT_FOLDER}' im Hintergrund gestartet."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nextcloud KI-Sorter CLI / Server")
    parser.add_argument("--file", help="Relativer Nextcloud Dateipfad zum Verarbeiten (CLI-Modus)")
    parser.add_argument("--user", help="Nextcloud Benutzername (CLI-Modus)")
    parser.add_argument("--reindex", action="store_true", help="Bestehende Dokumente unter TARGET_ROOT_FOLDER indizieren")
    parser.add_argument("--server", action="store_true", help="FastAPI Server starten")

    args = parser.parse_args()

    # Konfiguration beim Starten prüfen und validieren
    try:
        Config.validate()
        logger.info("Konfigurationsvalidierung erfolgreich.")
    except Exception as err:
        logger.error(f"Konfigurationsfehler beim Start: {err}")
        if not args.file and not args.reindex:
            sys.exit(1)

    if args.reindex:
        summary = DocumentSorterService.reindex_documents(user=args.user)
        print(json.dumps(summary, indent=2))
    elif args.file:
        res = DocumentSorterService.process_document(args.file, args.user)
        print(res.model_dump_json(indent=2))
    else:
        logger.info(f"Starte Webhook Server auf {Config.HOST}:{Config.PORT} mit AI_PROVIDER='{Config.AI_PROVIDER}'...")
        uvicorn.run(app, host=Config.HOST, port=Config.PORT)
