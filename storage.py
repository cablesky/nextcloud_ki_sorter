import os
import sqlite3
import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from config import Config

logger = logging.getLogger("storage")


@dataclass
class DocumentRecord:
    """Repräsentiert ein indiziertes Dokument im Duplikat-Speicher."""
    nc_path: str
    etag: Optional[str] = None
    file_size: Optional[int] = None
    raw_sha256: Optional[str] = None
    ocr_sha256: Optional[str] = None
    text_sha256: Optional[str] = None
    text_snippet: str = ""
    embedding_model: Optional[str] = None
    embedding: Optional[bytes] = None


class DocumentStore:
    """
    Persistenter Dokumenten-Index für Duplikatserkennung & Embeddings.
    Unterstützt PostgreSQL (über DATABASE_URL) sowie SQLite als Zero-Config-Fallback.
    """

    _instance: Optional["DocumentStore"] = None
    _init_lock = threading.Lock()

    def __init__(self, database_url: Optional[str] = None, sqlite_path: Optional[str] = None):
        self.database_url = (database_url if database_url is not None else Config.DATABASE_URL).strip()
        self.sqlite_path = (sqlite_path if sqlite_path is not None else Config.DUPLICATE_DB_PATH).strip()
        self.backend = "postgres" if self.database_url.startswith(("postgres://", "postgresql://")) else "sqlite"
        self._ph = "%s" if self.backend == "postgres" else "?"
        self._db_lock = threading.Lock()
        self._init_schema()

    @classmethod
    def get_instance(cls) -> "DocumentStore":
        with cls._init_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @classmethod
    def reset_instance(cls):
        """Setzt die Singleton-Instanz zurück (z. B. für Tests)."""
        with cls._init_lock:
            cls._instance = None

    @contextmanager
    def _connection(self):
        if self.backend == "postgres":
            try:
                import psycopg
            except ImportError as exc:
                raise RuntimeError(
                    "DATABASE_URL ist für PostgreSQL gesetzt, aber 'psycopg' ist nicht installiert."
                ) from exc
            conn = psycopg.connect(self.database_url, connect_timeout=10)
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        else:
            db_dir = os.path.dirname(os.path.abspath(self.sqlite_path))
            if db_dir:
                os.makedirs(db_dir, exist_ok=True)
            with self._db_lock:
                conn = sqlite3.connect(self.sqlite_path, timeout=30)
                conn.execute("PRAGMA journal_mode=WAL;")
                try:
                    yield conn
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
                finally:
                    conn.close()

    def _init_schema(self):
        blob_type = "BYTEA" if self.backend == "postgres" else "BLOB"
        id_col = "SERIAL PRIMARY KEY" if self.backend == "postgres" else "INTEGER PRIMARY KEY AUTOINCREMENT"

        ddl_statements = [
            f"""
            CREATE TABLE IF NOT EXISTS documents (
                id {id_col},
                nc_path TEXT NOT NULL UNIQUE,
                etag TEXT,
                file_size BIGINT,
                raw_sha256 TEXT,
                ocr_sha256 TEXT,
                text_sha256 TEXT,
                text_snippet TEXT NOT NULL DEFAULT '',
                embedding_model TEXT,
                embedding {blob_type},
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_documents_raw_sha256 ON documents (raw_sha256)",
            "CREATE INDEX IF NOT EXISTS idx_documents_ocr_sha256 ON documents (ocr_sha256)",
            "CREATE INDEX IF NOT EXISTS idx_documents_text_sha256 ON documents (text_sha256)",
            "CREATE INDEX IF NOT EXISTS idx_documents_emb_model ON documents (embedding_model)",
        ]

        with self._connection() as conn:
            cur = conn.cursor()
            for stmt in ddl_statements:
                cur.execute(stmt)
        logger.info(f"DocumentStore initialisiert (Backend: {self.backend}).")

    @staticmethod
    def _row_to_record(row) -> DocumentRecord:
        raw_emb = row[8]
        emb_bytes = bytes(raw_emb) if raw_emb is not None else None
        return DocumentRecord(
            nc_path=row[0],
            etag=row[1],
            file_size=row[2],
            raw_sha256=row[3],
            ocr_sha256=row[4],
            text_sha256=row[5],
            text_snippet=row[6] or "",
            embedding_model=row[7],
            embedding=emb_bytes,
        )

    def _find_first_by_column(self, column: str, value: str) -> Optional[DocumentRecord]:
        if not value:
            return None
        query = (
            "SELECT nc_path, etag, file_size, raw_sha256, ocr_sha256, text_sha256, "
            f"text_snippet, embedding_model, embedding FROM documents WHERE {column} = {self._ph} LIMIT 1"
        )
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(query, (value,))
            row = cur.fetchone()
            return self._row_to_record(row) if row else None

    def find_by_raw_hash(self, raw_sha256: str) -> Optional[DocumentRecord]:
        return self._find_first_by_column("raw_sha256", raw_sha256)

    def find_by_ocr_hash(self, ocr_sha256: str) -> Optional[DocumentRecord]:
        return self._find_first_by_column("ocr_sha256", ocr_sha256)

    def find_by_text_hash(self, text_sha256: str) -> Optional[DocumentRecord]:
        return self._find_first_by_column("text_sha256", text_sha256)

    def get_by_path(self, nc_path: str) -> Optional[DocumentRecord]:
        return self._find_first_by_column("nc_path", nc_path.strip("/"))

    def list_embeddings(self, embedding_model: str) -> List[Tuple[str, str, bytes]]:
        """Gibt (nc_path, text_snippet, embedding_bytes) für das aktive Embedding-Modell zurück."""
        query = (
            "SELECT nc_path, text_snippet, embedding FROM documents "
            f"WHERE embedding IS NOT NULL AND embedding_model = {self._ph}"
        )
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(query, (embedding_model,))
            rows = cur.fetchall()
            return [(r[0], r[1] or "", bytes(r[2])) for r in rows if r[2] is not None]

    def upsert_document(self, record: DocumentRecord):
        """Fügt ein Dokument ein oder aktualisiert es anhand von nc_path."""
        clean_path = record.nc_path.strip("/")
        ph = self._ph
        sql = f"""
            INSERT INTO documents (
                nc_path, etag, file_size, raw_sha256, ocr_sha256,
                text_sha256, text_snippet, embedding_model, embedding, updated_at
            )
            VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, CURRENT_TIMESTAMP)
            ON CONFLICT (nc_path) DO UPDATE SET
                etag = EXCLUDED.etag,
                file_size = EXCLUDED.file_size,
                raw_sha256 = EXCLUDED.raw_sha256,
                ocr_sha256 = EXCLUDED.ocr_sha256,
                text_sha256 = EXCLUDED.text_sha256,
                text_snippet = EXCLUDED.text_snippet,
                embedding_model = EXCLUDED.embedding_model,
                embedding = EXCLUDED.embedding,
                updated_at = CURRENT_TIMESTAMP
        """
        params = (
            clean_path.replace("\x00", ""),
            record.etag.replace("\x00", "") if record.etag else record.etag,
            record.file_size,
            record.raw_sha256,
            record.ocr_sha256,
            record.text_sha256,
            (record.text_snippet or "").replace("\x00", ""),
            record.embedding_model,
            record.embedding,
        )
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)

    def update_path(self, old_path: str, new_path: str):
        """Aktualisiert den Pfad nach einer Umsortierung (relocate_files)."""
        old_clean = old_path.strip("/")
        new_clean = new_path.strip("/")
        if not old_clean or not new_clean or old_clean == new_clean:
            return
        ph = self._ph
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(f"DELETE FROM documents WHERE nc_path = {ph}", (new_clean,))
            cur.execute(
                f"UPDATE documents SET nc_path = {ph}, updated_at = CURRENT_TIMESTAMP WHERE nc_path = {ph}",
                (new_clean, old_clean),
            )

    def delete_by_path(self, nc_path: str):
        """Entfernt einen veralteten Eintrag aus dem Index."""
        clean_path = nc_path.strip("/")
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(f"DELETE FROM documents WHERE nc_path = {self._ph}", (clean_path,))

    def get_all_etags(self) -> Dict[str, Optional[str]]:
        """Gibt eine Map {nc_path: etag} für inkrementelle Re-Indizierung zurück."""
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT nc_path, etag FROM documents")
            return {row[0]: row[1] for row in cur.fetchall()}

    def get_all_index_states(self) -> Dict[str, Tuple[Optional[str], Optional[str], bool, Optional[str]]]:
        """Gibt {nc_path: (etag, embedding_model, has_embedding, text_sha256)} zurück."""
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT nc_path, etag, embedding_model, embedding IS NOT NULL, text_sha256 FROM documents")
            return {row[0]: (row[1], row[2], bool(row[3]), row[4]) for row in cur.fetchall()}

    def update_embedding(self, nc_path: str, embedding_model: str, embedding: bytes):
        """Aktualisiert nachträglich nur das Embedding eines bereits indizierten Dokuments."""
        clean_path = nc_path.strip("/")
        ph = self._ph
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute(
                f"UPDATE documents SET embedding_model = {ph}, embedding = {ph}, updated_at = CURRENT_TIMESTAMP WHERE nc_path = {ph}",
                (embedding_model, embedding, clean_path),
            )

    def count_documents(self) -> int:
        with self._connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM documents")
            row = cur.fetchone()
            return int(row[0]) if row else 0
