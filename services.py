import os
import html
import tempfile
import logging
import threading
import requests
from typing import Dict, Optional
from pydantic import BaseModel

from config import Config
from cache import CacheService
from nc_client import NextcloudClient
from ocr_processor import OCRProcessor
from ai_classifier import get_ai_classifier
from duplicate_detector import DuplicateDetector, DuplicateMatch

logger = logging.getLogger("services")


class ProcessResponse(BaseModel):
    status: str
    original_path: str
    target_path: Optional[str] = None
    duplicate_of: Optional[str] = None
    reasoning: Optional[str] = None


class TelegramNotifier:
    """Service zum Versenden von Benachrichtigungen über Telegram."""

    @staticmethod
    def _send_html(text: str) -> bool:
        token = Config.TELEGRAM_BOT_TOKEN
        chat_id = Config.TELEGRAM_CHAT_ID

        if not token or not chat_id:
            logger.debug("Telegram-Benachrichtigung übersprungen (TELEGRAM_BOT_TOKEN oder TELEGRAM_CHAT_ID nicht gesetzt).")
            return False

        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
        }

        try:
            logger.info(f"Sende Telegram-Benachrichtigung an Chat ID {chat_id}...")
            response = requests.post(url, json=payload, timeout=10)
            if response.status_code == 200:
                logger.info("Telegram-Benachrichtigung erfolgreich gesendet.")
                return True
            logger.warning(f"Fehler beim Senden der Telegram-Nachricht ({response.status_code}): {response.text}")
            return False
        except Exception as e:
            logger.error(f"Ausnahme beim Senden der Telegram-Benachrichtigung: {e}")
            return False

    @classmethod
    def send(
        cls,
        original_filename: str,
        target_folder: str,
        suggested_filename: str,
        reasoning: str,
        ai_provider: str,
        created_new_folder: bool = False,
        relocated_count: int = 0
    ) -> bool:
        orig_esc = html.escape(original_filename)
        folder_esc = html.escape(target_folder)
        sug_esc = html.escape(suggested_filename)
        prov_esc = html.escape(ai_provider)
        reason_esc = html.escape(reasoning) if reasoning else ""

        text = (
            "<b>📄 Neues Dokument einsortiert!</b>\n\n"
            f"<b>📁 Zielordner:</b> <code>{folder_esc}</code>\n"
            f"<b>📝 Neuer Dateiname:</b> <code>{sug_esc}</code>\n"
            f"<b>📑 Original:</b> <code>{orig_esc}</code>\n"
            f"<b>🤖 KI-Anbieter:</b> <code>{prov_esc}</code>\n"
        )
        if created_new_folder:
            text += "✨ <i>Neuer Ordner wurde in Nextcloud erstellt.</i>\n"
        if relocated_count > 0:
            text += f"📦 <i>{relocated_count} bereits vorhandene(s) Dokument(e) dort hinein umsortiert.</i>\n"
        if reason_esc:
            text += f"\n💡 <b>Begründung:</b> {reason_esc}"

        return cls._send_html(text)

    @classmethod
    def send_duplicate(
        cls,
        original_filename: str,
        matched_path: str,
        action_desc: str,
        match_stage: str,
        reasoning: str,
    ) -> bool:
        text = (
            "<b>⚠️ Duplikat erkannt!</b>\n\n"
            f"<b>📑 Datei:</b> <code>{html.escape(original_filename)}</code>\n"
            f"<b>🔁 Bereits vorhanden:</b> <code>{html.escape(matched_path)}</code>\n"
            f"<b>🔎 Erkennung:</b> <code>{html.escape(match_stage)}</code>\n"
            f"<b>⚙️ Aktion:</b> {html.escape(action_desc)}\n"
        )
        if reasoning:
            text += f"\n💡 <b>Details:</b> {html.escape(reasoning)}"
        return cls._send_html(text)


class DocumentSorterService:
    """Zentraler Orchestrierungs-Service für die Dokumentensortierung inkl. Duplikatserkennung."""

    _processing_lock = threading.Lock()

    @staticmethod
    def _handle_duplicate(
        nc_client: NextcloudClient,
        clean_nc_path: str,
        current_filename: str,
        match: DuplicateMatch,
    ) -> ProcessResponse:
        action = Config.DUPLICATE_ACTION
        dup_target_path: Optional[str] = None

        if action == "move":
            dup_dir = Config.DUPLICATE_FOLDER.strip("/")
            requested_dup_path = f"{dup_dir}/{current_filename}"
            _, dup_target_path = nc_client.move_file(clean_nc_path, requested_dup_path)
            action_desc = f"Verschoben nach '{dup_target_path}'"
        elif action == "delete":
            nc_client.delete_file(clean_nc_path)
            action_desc = "In Nextcloud gelöscht"
        else:
            action_desc = "Im Posteingang belassen (übersprungen)"

        logger.info(
            f"DUPLICATE ({match.match_stage}): '{clean_nc_path}' ist Duplikat von '{match.matched_path}'. {action_desc}"
        )

        TelegramNotifier.send_duplicate(
            original_filename=current_filename,
            matched_path=match.matched_path or "",
            action_desc=action_desc,
            match_stage=match.match_stage or "unknown",
            reasoning=match.reasoning,
        )

        return ProcessResponse(
            status="duplicate",
            original_path=clean_nc_path,
            target_path=dup_target_path,
            duplicate_of=match.matched_path,
            reasoning=f"{match.reasoning} ({action_desc})",
        )

    @classmethod
    def process_document(cls, nc_file_path: str, user: Optional[str] = None) -> ProcessResponse:
        """Führt die komplette Verarbeitungs-Pipeline für ein Dokument aus."""
        clean_nc_path = NextcloudClient.normalize_inbox_path(nc_file_path, user)
        logger.info(f"== Starte Verarbeitung für: {clean_nc_path} (User: {user or Config.NEXTCLOUD_USER}) ==")

        cache = CacheService.get_instance()
        if not cache.acquire_inflight_lock(clean_nc_path, ttl=Config.INFLIGHT_LOCK_TTL):
            logger.info(f"Überspringe '{clean_nc_path}': Inflight-Lock aktiv (Doppel-Trigger verhindert).")
            return ProcessResponse(
                status="skipped",
                original_path=clean_nc_path,
                reasoning="Datei wird bereits verarbeitet oder wurde soeben per OCR aktualisiert.",
            )

        try:
            with cls._processing_lock:
                nc_client = NextcloudClient(user=user)
                if not nc_client.file_exists(clean_nc_path):
                    logger.info(f"Überspringe '{clean_nc_path}': Datei existiert nicht mehr in Nextcloud.")
                    return ProcessResponse(
                        status="skipped",
                        original_path=clean_nc_path,
                        reasoning="Datei existiert nicht mehr im Posteingang.",
                    )

                try:
                    classifier = get_ai_classifier()
                except Exception as e:
                    logger.error(f"Fehler beim Erstellen des KI-Classifiers ({Config.AI_PROVIDER}): {e}")
                    return ProcessResponse(
                        status="error",
                        original_path=clean_nc_path,
                        reasoning=f"KI-Konfigurationsfehler: {e}",
                    )

                detector = DuplicateDetector()
                current_filename = os.path.basename(clean_nc_path)

                with tempfile.TemporaryDirectory() as tmp_dir:
                    local_input = os.path.join(tmp_dir, current_filename)
                    local_output = os.path.join(tmp_dir, f"ocr_{current_filename}")

                    # 1. Datei aus Nextcloud herunterladen
                    try:
                        nc_client.download_file(clean_nc_path, local_input)
                    except Exception as e:
                        logger.error(f"Fehler beim Download: {e}")
                        return ProcessResponse(status="error", original_path=clean_nc_path, reasoning=f"Download-Fehler: {e}")

                    # Stufe 1 Duplikatprüfung (raw_sha256 vor OCR)
                    raw_hash, pre_match = detector.check_before_ocr(nc_client, local_input)
                    if pre_match.is_duplicate:
                        try:
                            return cls._handle_duplicate(nc_client, clean_nc_path, current_filename, pre_match)
                        except Exception as e:
                            logger.error(f"Fehler bei Duplikat-Behandlung: {e}")
                            return ProcessResponse(status="error", original_path=clean_nc_path, reasoning=f"Duplikat-Aktion fehlgeschlagen: {e}")

                    # 2. OCR durchführen / prüfen
                    ocr_pdf, text = OCRProcessor.ensure_ocr(local_input, local_output)
                    if not text.strip():
                        logger.warning(f"Kein Text aus {clean_nc_path} extrahierbar.")

                    # Falls OCR eine neue Datei erzeugt hat, zu Nextcloud hochladen
                    ocr_created = ocr_pdf != local_input and os.path.exists(ocr_pdf)
                    if ocr_created:
                        try:
                            nc_client.upload_file(ocr_pdf, clean_nc_path)
                        except Exception as e:
                            logger.error(f"Fehler beim Upload des OCR-PDFs zu Nextcloud: {e}")

                    # Stufen 2–4 Duplikatprüfung (text_sha256 + Embedding + KI-Verifikation)
                    ocr_hash, text_hash, query_vec, post_match = detector.check_after_ocr(
                        nc_client=nc_client,
                        classifier=classifier,
                        text=text,
                        ocr_pdf_path=ocr_pdf if ocr_created else None,
                    )
                    if post_match.is_duplicate:
                        try:
                            return cls._handle_duplicate(nc_client, clean_nc_path, current_filename, post_match)
                        except Exception as e:
                            logger.error(f"Fehler bei Duplikat-Behandlung: {e}")
                            return ProcessResponse(status="error", original_path=clean_nc_path, reasoning=f"Duplikat-Aktion fehlgeschlagen: {e}")

                    # 3. Nextcloud Zielordner-Baum scannen (mit Redis/In-Memory Cache)
                    logger.info(f"Scanne Ordnerstruktur unter '{Config.TARGET_ROOT_FOLDER}'...")
                    folder_structure = nc_client.get_folder_structure_and_samples(Config.TARGET_ROOT_FOLDER)

                    # 4. KI-Analyse
                    classification = classifier.classify_document(
                        document_text=text,
                        current_filename=current_filename,
                        folder_structure=folder_structure
                    )
                    logger.info(f"KI-Begründung: {classification.reasoning}")

                    # Ordner-Neuerstellung & Schwellenwertprüfung
                    created_new_folder = False
                    relocated_files_count = 0
                    actual_target_folder = classification.target_folder

                    if classification.is_new_folder and Config.ALLOW_NEW_FOLDERS:
                        total_docs = 1 + len(classification.files_to_relocate)
                        if total_docs >= Config.MIN_DOCUMENTS_FOR_NEW_FOLDER:
                            logger.info(f"Neuer Ordner '{classification.target_folder}' erfüllt Mindestanzahl ({total_docs} >= {Config.MIN_DOCUMENTS_FOR_NEW_FOLDER}). Erstelle Ordner...")
                            nc_client.ensure_directory_exists(classification.target_folder)
                            created_new_folder = True
                            actual_target_folder = classification.target_folder

                            if Config.AUTO_REORGANIZE_EXISTING and classification.files_to_relocate:
                                relocated = nc_client.relocate_files(classification.files_to_relocate, actual_target_folder)
                                relocated_files_count = len(relocated)
                                for old_path, new_path in relocated:
                                    detector.store.update_path(old_path, new_path)
                                logger.info(f"{relocated_files_count} bestehende Dokumente wurden in den neuen Ordner '{actual_target_folder}' umsortiert.")
                        else:
                            logger.info(f"Neuer Ordner '{classification.target_folder}' verworfen, da nur {total_docs}/{Config.MIN_DOCUMENTS_FOR_NEW_FOLDER} Dokumente vorhanden. Nutze Ausweichordner '{classification.fallback_folder}'.")
                            actual_target_folder = classification.fallback_folder or Config.TARGET_ROOT_FOLDER
                            classification.reasoning += f" (Neuer Ordner '{classification.target_folder}' verworfen, da nur {total_docs}/{Config.MIN_DOCUMENTS_FOR_NEW_FOLDER} Dokumente vorhanden. Verwende '{actual_target_folder}')"
                    else:
                        actual_target_folder = classification.target_folder

                    # Target Pfad zusammensetzen
                    target_dir = actual_target_folder.strip("/")
                    target_file_path = f"{target_dir}/{classification.suggested_filename}"

                    # Fallback-Check bei Namenskollision (schützt auch ohne vorheriges --reindex)
                    collision_match = detector.check_collision_target(
                        nc_client=nc_client,
                        classifier=classifier,
                        target_file_path=target_file_path,
                        new_raw_hash=raw_hash,
                        new_text_hash=text_hash,
                        new_text=text,
                    )
                    if collision_match.is_duplicate:
                        try:
                            return cls._handle_duplicate(nc_client, clean_nc_path, current_filename, collision_match)
                        except Exception as e:
                            logger.error(f"Fehler bei Kollisions-Duplikat-Behandlung: {e}")
                            return ProcessResponse(status="error", original_path=clean_nc_path, reasoning=f"Duplikat-Aktion fehlgeschlagen: {e}")

                    # 5. Verschieben & Umbenennen in Nextcloud per WebDAV
                    try:
                        _, final_target_file_path = nc_client.move_file(clean_nc_path, target_file_path)
                        logger.info(f"SUCCESS: Datei einsortiert unter -> {final_target_file_path}")

                        # Dokument im Duplikat-Index registrieren
                        active_local_file = ocr_pdf if os.path.exists(ocr_pdf) else local_input
                        final_etag = nc_client.get_file_etag(final_target_file_path)
                        detector.index_document(
                            nc_path=final_target_file_path,
                            raw_sha256=raw_hash,
                            ocr_sha256=ocr_hash,
                            text=text,
                            text_sha256=text_hash,
                            embedding_vec=query_vec,
                            etag=final_etag,
                            file_size=os.path.getsize(active_local_file),
                            classifier=classifier,
                        )

                        final_filename = os.path.basename(final_target_file_path)

                        # Telegram-Benachrichtigung senden
                        TelegramNotifier.send(
                            original_filename=current_filename,
                            target_folder=actual_target_folder,
                            suggested_filename=final_filename,
                            reasoning=classification.reasoning,
                            ai_provider=Config.AI_PROVIDER,
                            created_new_folder=created_new_folder,
                            relocated_count=relocated_files_count
                        )

                        return ProcessResponse(
                            status="success",
                            original_path=clean_nc_path,
                            target_path=final_target_file_path,
                            reasoning=classification.reasoning
                        )
                    except Exception as e:
                        logger.error(f"Fehler beim Verschieben per WebDAV: {e}")
                        return ProcessResponse(
                            status="error",
                            original_path=clean_nc_path,
                            reasoning=f"Verschiebe-Fehler: {e}"
                        )
        finally:
            cache.release_inflight_lock(clean_nc_path)

    @classmethod
    def reindex_documents(cls, user: Optional[str] = None) -> Dict[str, int]:
        """Indiziert bestehende PDF-Dokumente unter TARGET_ROOT_FOLDER inkrementell."""
        with cls._processing_lock:
            nc_client = NextcloudClient(user=user)
            classifier = get_ai_classifier() if Config.ENABLE_EMBEDDING_SEARCH else None
            detector = DuplicateDetector()
            return detector.reindex_target_folder(nc_client, classifier=classifier)
