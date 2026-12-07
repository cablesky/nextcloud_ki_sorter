import os
import re
import hashlib
import tempfile
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import Config
from storage import DocumentRecord, DocumentStore
from ocr_processor import OCRProcessor

logger = logging.getLogger("duplicate_detector")

MIN_TEXT_LENGTH = 50
TEXT_SNIPPET_LEN = 4000


@dataclass
class DuplicateMatch:
    """Ergebnis einer Duplikatprüfung."""
    is_duplicate: bool
    matched_path: Optional[str] = None
    match_stage: Optional[str] = None  # raw_sha256 | ocr_sha256 | text_sha256 | embedding_ai | collision
    similarity: Optional[float] = None
    reasoning: str = ""


class DuplicateDetector:
    """4-Stufen-Duplikatserkennung (Byte-Hash, Text-Hash, Embedding-Suche, KI-Verifikation)."""

    def __init__(self, store: Optional[DocumentStore] = None):
        self.store = store or DocumentStore.get_instance()

    @staticmethod
    def compute_file_sha256(file_path: str) -> str:
        """Berechnet den SHA-256-Hash über die Bytes einer Datei."""
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalisiert extrahierten Text für stabile Hashes (Kleinbuchstaben, einheitliche Leerzeichen)."""
        if not text:
            return ""
        return re.sub(r"\s+", " ", text).strip().lower()

    @classmethod
    def compute_text_sha256(cls, text: str) -> Optional[str]:
        """Berechnet den SHA-256-Hash des normalisierten Textes (nur ab MIN_TEXT_LENGTH)."""
        norm = cls.normalize_text(text)
        if len(norm) < MIN_TEXT_LENGTH:
            return None
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()

    @staticmethod
    def pack_embedding(vector: Optional[List[float]]) -> Optional[bytes]:
        """Normalisiert einen Vektor (L2) und serialisiert ihn kompakt als float32-Bytes."""
        if not vector:
            return None
        arr = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            return None
        arr = arr / norm
        return arr.tobytes()

    @staticmethod
    def unpack_embedding(blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32)

    def _verify_live_match(self, nc_client, matched_path: str) -> bool:
        """Prüft in Nextcloud, ob das gematchte Original noch existiert; bereinigt sonst veralteten DB-Eintrag."""
        if nc_client.file_exists(matched_path):
            return True
        logger.info(f"Veralteter Index-Eintrag entfernt (in Nextcloud nicht mehr vorhanden): {matched_path}")
        self.store.delete_by_path(matched_path)
        return False

    def check_before_ocr(self, nc_client, local_raw_path: str) -> Tuple[str, DuplicateMatch]:
        """
        Stufe 1: Prüft raw_sha256 der heruntergeladenen Datei vor OCR.
        Gibt (raw_sha256, DuplicateMatch) zurück.
        """
        raw_hash = self.compute_file_sha256(local_raw_path)
        if not Config.ENABLE_DUPLICATE_CHECK:
            return raw_hash, DuplicateMatch(is_duplicate=False)

        record = self.store.find_by_raw_hash(raw_hash) or self.store.find_by_ocr_hash(raw_hash)
        if record and self._verify_live_match(nc_client, record.nc_path):
            return raw_hash, DuplicateMatch(
                is_duplicate=True,
                matched_path=record.nc_path,
                match_stage="raw_sha256",
                similarity=1.0,
                reasoning=f"Exakte Datei-Kopie (SHA-256) von '{record.nc_path}'.",
            )
        return raw_hash, DuplicateMatch(is_duplicate=False)

    def _find_top_embedding_candidates(
        self,
        query_vector: List[float],
        embedding_model: str,
        top_k: int = 3,
        threshold: Optional[float] = None,
    ) -> List[Tuple[str, str, float]]:
        """Berechnet per numpy die Cosine-Similarity gegen gespeicherte Vektoren desselben Modells."""
        min_sim = Config.EMBEDDING_SIMILARITY_THRESHOLD if threshold is None else threshold
        packed_query = self.pack_embedding(query_vector)
        if packed_query is None:
            return []

        q_arr = self.unpack_embedding(packed_query)
        q_dim = q_arr.shape[0]
        rows = self.store.list_embeddings(embedding_model)
        if not rows:
            return []

        valid_meta: List[Tuple[str, str]] = []
        vectors: List[np.ndarray] = []
        for nc_path, snippet, blob in rows:
            arr = self.unpack_embedding(blob)
            if arr.shape[0] == q_dim:
                valid_meta.append((nc_path, snippet))
                vectors.append(arr)

        if not vectors:
            return []

        matrix = np.vstack(vectors)
        sims = matrix @ q_arr
        top_indices = np.argsort(sims)[::-1][:top_k]

        candidates: List[Tuple[str, str, float]] = []
        for idx in top_indices:
            score = float(sims[idx])
            if score >= min_sim:
                nc_path, snippet = valid_meta[int(idx)]
                candidates.append((nc_path, snippet, score))
        return candidates

    def check_after_ocr(
        self,
        nc_client,
        classifier,
        text: str,
        ocr_pdf_path: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str], Optional[List[float]], DuplicateMatch]:
        """
        Stufen 2–4 nach OCR:
        - Stufe 2: ocr_sha256 & text_sha256
        - Stufe 3: Embedding-Suche (Top-3 ab Schwellenwert)
        - Stufe 4: LLM-Verifikation (Datum, Rechnungsnr., Betrag)
        Gibt (ocr_sha256, text_sha256, query_embedding, DuplicateMatch) zurück.
        """
        ocr_hash = self.compute_file_sha256(ocr_pdf_path) if (ocr_pdf_path and os.path.exists(ocr_pdf_path)) else None
        text_hash = self.compute_text_sha256(text)

        if not Config.ENABLE_DUPLICATE_CHECK:
            return ocr_hash, text_hash, None, DuplicateMatch(is_duplicate=False)

        # Stufe 2a: OCR-Datei-Hash
        if ocr_hash:
            rec = self.store.find_by_ocr_hash(ocr_hash) or self.store.find_by_raw_hash(ocr_hash)
            if rec and self._verify_live_match(nc_client, rec.nc_path):
                return ocr_hash, text_hash, None, DuplicateMatch(
                    is_duplicate=True,
                    matched_path=rec.nc_path,
                    match_stage="ocr_sha256",
                    similarity=1.0,
                    reasoning=f"Identische OCR-Datei von '{rec.nc_path}'.",
                )

        # Guard: Ohne ausreichenden Text keine Text-Hash- oder Embedding-Prüfung
        if not text_hash:
            return ocr_hash, None, None, DuplicateMatch(is_duplicate=False)

        # Stufe 2b: Normalisierter Text-Hash
        rec = self.store.find_by_text_hash(text_hash)
        if rec and self._verify_live_match(nc_client, rec.nc_path):
            return ocr_hash, text_hash, None, DuplicateMatch(
                is_duplicate=True,
                matched_path=rec.nc_path,
                match_stage="text_sha256",
                similarity=1.0,
                reasoning=f"Identischer Dokumententext (Text-SHA-256) wie '{rec.nc_path}'.",
            )

        # Stufe 3 & 4: Embedding-Suche + LLM-Verifikation
        query_vec: Optional[List[float]] = None
        if Config.ENABLE_EMBEDDING_SEARCH and classifier is not None:
            query_vec = classifier.get_embedding(text)
            if query_vec:
                active_model = Config.get_active_embedding_model()
                candidates = self._find_top_embedding_candidates(query_vec, active_model, top_k=3)
                for cand_path, cand_snippet, sim in candidates:
                    if not self._verify_live_match(nc_client, cand_path):
                        continue

                    if Config.DUPLICATE_AI_VERIFY:
                        verdict = classifier.verify_duplicate(text, cand_snippet, cand_path)
                        logger.info(
                            f"Duplikat-Verifikation für '{cand_path}' (Sim={sim:.3f}): "
                            f"is_duplicate={verdict.is_duplicate} ({verdict.reasoning})"
                        )
                        if verdict.is_duplicate:
                            return ocr_hash, text_hash, query_vec, DuplicateMatch(
                                is_duplicate=True,
                                matched_path=cand_path,
                                match_stage="embedding_ai",
                                similarity=sim,
                                reasoning=f"KI-verifiziertes Duplikat von '{cand_path}' (Ähnlichkeit {sim:.2%}): {verdict.reasoning}",
                            )
                    else:
                        return ocr_hash, text_hash, query_vec, DuplicateMatch(
                            is_duplicate=True,
                            matched_path=cand_path,
                            match_stage="embedding",
                            similarity=sim,
                            reasoning=f"Semantisch ähnliches Duplikat von '{cand_path}' (Ähnlichkeit {sim:.2%}).",
                        )

        return ocr_hash, text_hash, query_vec, DuplicateMatch(is_duplicate=False)

    def check_collision_target(
        self,
        nc_client,
        classifier,
        target_file_path: str,
        new_raw_hash: str,
        new_text_hash: Optional[str],
        new_text: str,
    ) -> DuplicateMatch:
        """
        Fallback-Prüfung bei Namenskollision im Zielordner (schützt auch Alt-Dateien ohne vorheriges --reindex).
        """
        if not Config.ENABLE_DUPLICATE_CHECK or not nc_client.file_exists(target_file_path):
            return DuplicateMatch(is_duplicate=False)

        clean_target = target_file_path.strip("/")
        existing_rec = self.store.get_by_path(clean_target)
        current_etag = nc_client.get_file_etag(clean_target)

        # Wenn die Zieldatei noch nicht im Index ist (oder geändert wurde), on-the-fly indizieren
        if not existing_rec or (current_etag and existing_rec.etag != current_etag):
            with tempfile.TemporaryDirectory() as tmp_dir:
                local_existing = os.path.join(tmp_dir, os.path.basename(clean_target))
                try:
                    nc_client.download_file(clean_target, local_existing)
                    ex_raw = self.compute_file_sha256(local_existing)
                    ex_text = OCRProcessor.extract_text(local_existing)
                    ex_text_hash = self.compute_text_sha256(ex_text)
                    ex_vec = (
                        classifier.get_embedding(ex_text)
                        if (ex_text_hash and Config.ENABLE_EMBEDDING_SEARCH and classifier is not None)
                        else None
                    )
                    existing_rec = DocumentRecord(
                        nc_path=clean_target,
                        etag=current_etag,
                        file_size=os.path.getsize(local_existing),
                        raw_sha256=ex_raw,
                        text_sha256=ex_text_hash,
                        text_snippet=ex_text[:TEXT_SNIPPET_LEN],
                        embedding_model=Config.get_active_embedding_model() if ex_vec else None,
                        embedding=self.pack_embedding(ex_vec),
                    )
                    self.store.upsert_document(existing_rec)
                except Exception as exc:
                    logger.warning(f"On-the-fly-Prüfung der Kollisionsdatei '{clean_target}' fehlgeschlagen: {exc}")
                    return DuplicateMatch(is_duplicate=False)

        if existing_rec.raw_sha256 == new_raw_hash:
            return DuplicateMatch(
                is_duplicate=True,
                matched_path=clean_target,
                match_stage="collision_raw",
                similarity=1.0,
                reasoning=f"Zieldatei '{clean_target}' hat identischen Datei-Hash.",
            )
        if new_text_hash and existing_rec.text_sha256 == new_text_hash:
            return DuplicateMatch(
                is_duplicate=True,
                matched_path=clean_target,
                match_stage="collision_text",
                similarity=1.0,
                reasoning=f"Zieldatei '{clean_target}' hat identischen Dokumententext.",
            )
        if Config.DUPLICATE_AI_VERIFY and classifier is not None and new_text_hash and existing_rec.text_snippet:
            verdict = classifier.verify_duplicate(new_text, existing_rec.text_snippet, clean_target)
            if verdict.is_duplicate:
                return DuplicateMatch(
                    is_duplicate=True,
                    matched_path=clean_target,
                    match_stage="collision_ai",
                    reasoning=f"Kollisionsdatei '{clean_target}' per KI als Duplikat bestätigt: {verdict.reasoning}",
                )

        return DuplicateMatch(is_duplicate=False)

    def index_document(
        self,
        nc_path: str,
        raw_sha256: Optional[str],
        ocr_sha256: Optional[str],
        text: str,
        text_sha256: Optional[str],
        embedding_vec: Optional[List[float]],
        etag: Optional[str] = None,
        file_size: Optional[int] = None,
        classifier=None,
    ):
        """Speichert oder aktualisiert ein erfolgreich einsortiertes Dokument im Index."""
        vec = embedding_vec
        if vec is None and text_sha256 and Config.ENABLE_EMBEDDING_SEARCH and classifier is not None:
            vec = classifier.get_embedding(text)

        packed = self.pack_embedding(vec)
        record = DocumentRecord(
            nc_path=nc_path.strip("/"),
            etag=etag,
            file_size=file_size,
            raw_sha256=raw_sha256,
            ocr_sha256=ocr_sha256,
            text_sha256=text_sha256,
            text_snippet=(text or "")[:TEXT_SNIPPET_LEN],
            embedding_model=Config.get_active_embedding_model() if packed else None,
            embedding=packed,
        )
        self.store.upsert_document(record)

    def reindex_target_folder(self, nc_client, classifier=None) -> Dict[str, int]:
        """
        Synchronisiert den Index inkrementell mit allen PDFs unter Config.TARGET_ROOT_FOLDER.
        Bereits bekannte Dateien mit unverändertem ETag (und vorhandenem Embedding) werden übersprungen.
        Fehlende Embeddings (z. B. nach 429-Rate-Limit) werden ohne erneuten Download aus text_snippet nachgeholt.
        """
        import time

        root_folder = Config.TARGET_ROOT_FOLDER
        logger.info(f"Starte inkrementelle Re-Indizierung unter '{root_folder}'...")

        remote_pdfs = nc_client.list_all_pdfs(root_folder)
        remote_paths = {item["path"] for item in remote_pdfs}
        existing_states = self.store.get_all_index_states()
        active_emb_model = Config.get_active_embedding_model()

        removed = 0
        for db_path in list(existing_states.keys()):
            if db_path not in remote_paths:
                self.store.delete_by_path(db_path)
                removed += 1

        indexed = 0
        backfilled_embeddings = 0
        skipped = 0
        errors = 0

        with tempfile.TemporaryDirectory() as tmp_dir:
            for item in remote_pdfs:
                path = item["path"]
                etag = item.get("etag")
                size = item.get("size")

                state = existing_states.get(path)
                if state and etag and state[0] == etag:
                    _, db_emb_model, has_emb, db_text_hash = state
                    needs_embedding = (
                        Config.ENABLE_EMBEDDING_SEARCH
                        and classifier is not None
                        and bool(db_text_hash)
                        and (not has_emb or db_emb_model != active_emb_model)
                    )
                    if not needs_embedding:
                        skipped += 1
                        continue

                    # Fehlendes Embedding direkt aus vorhandenem text_snippet nachholen
                    rec = self.store.get_by_path(path)
                    if rec and rec.text_snippet:
                        vec = classifier.get_embedding(rec.text_snippet)
                        packed = self.pack_embedding(vec)
                        if packed:
                            self.store.update_embedding(path, active_emb_model, packed)
                            backfilled_embeddings += 1
                        if Config.AI_PROVIDER.lower() == "gemini":
                            time.sleep(0.5)
                        continue

                local_file = os.path.join(tmp_dir, os.path.basename(path))
                try:
                    nc_client.download_file(path, local_file)
                    raw_hash = self.compute_file_sha256(local_file)
                    text = OCRProcessor.extract_text(local_file)
                    text_hash = self.compute_text_sha256(text)
                    self.index_document(
                        nc_path=path,
                        raw_sha256=raw_hash,
                        ocr_sha256=None,
                        text=text,
                        text_sha256=text_hash,
                        embedding_vec=None,
                        etag=etag,
                        file_size=size or os.path.getsize(local_file),
                        classifier=classifier,
                    )
                    indexed += 1
                    if text_hash and Config.ENABLE_EMBEDDING_SEARCH and classifier is not None and Config.AI_PROVIDER.lower() == "gemini":
                        time.sleep(0.5)
                except Exception as exc:
                    logger.error(f"Fehler beim Indizieren von '{path}': {exc}")
                    errors += 1

        summary = {
            "total_remote": len(remote_pdfs),
            "indexed": indexed,
            "backfilled_embeddings": backfilled_embeddings,
            "skipped_unchanged": skipped,
            "removed_stale": removed,
            "errors": errors,
        }
        logger.info(f"Re-Indizierung abgeschlossen: {summary}")
        return summary
