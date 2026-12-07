import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

# Ensure project root is on sys.path
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from config import Config
from cache import CacheService
from storage import DocumentRecord, DocumentStore
from ai_classifier import ClassificationResult, DuplicateCheckResult, GeminiClassifier
from duplicate_detector import DuplicateDetector
from services import DocumentSorterService


class TestCacheAndStorage(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test.db")
        CacheService.reset_instance()
        DocumentStore.reset_instance()

    def tearDown(self):
        CacheService.reset_instance()
        DocumentStore.reset_instance()
        self.tmp_dir.cleanup()

    def test_cache_json_and_inflight_lock(self):
        cache = CacheService(redis_url="")
        self.assertFalse(cache.is_redis_active)

        cache.set_json("ki_sorter:folder_structure:a", {"/Dokumente": ["x.pdf"]}, ttl=60)
        self.assertEqual(cache.get_json("ki_sorter:folder_structure:a"), {"/Dokumente": ["x.pdf"]})
        cache.delete_prefix("ki_sorter:folder_structure:")
        self.assertIsNone(cache.get_json("ki_sorter:folder_structure:a"))

        self.assertTrue(cache.acquire_inflight_lock("Posteingang/a.pdf", ttl=60))
        self.assertFalse(cache.acquire_inflight_lock("Posteingang/a.pdf", ttl=60))
        cache.release_inflight_lock("Posteingang/a.pdf")
        self.assertTrue(cache.acquire_inflight_lock("Posteingang/a.pdf", ttl=60))

    def test_sqlite_store_crud_and_path_update(self):
        store = DocumentStore(database_url="", sqlite_path=self.db_path)
        self.assertEqual(store.backend, "sqlite")

        rec = DocumentRecord(
            nc_path="Dokumente/Rechnungen/2025-01_Telekom.pdf",
            etag="etag-1",
            file_size=1234,
            raw_sha256="raw-abc",
            ocr_sha256="ocr-abc",
            text_sha256="txt-abc",
            text_snippet="Telekom Rechnung Januar 2025",
            embedding_model="gemini:gemini-embedding-001:4",
            embedding=DuplicateDetector.pack_embedding([1.0, 0.0, 0.0, 0.0]),
        )
        store.upsert_document(rec)
        self.assertEqual(store.count_documents(), 1)
        self.assertEqual(store.find_by_raw_hash("raw-abc").nc_path, rec.nc_path)
        self.assertEqual(store.find_by_ocr_hash("ocr-abc").nc_path, rec.nc_path)
        self.assertEqual(store.find_by_text_hash("txt-abc").nc_path, rec.nc_path)

        new_path = "Dokumente/Telekom/2025-01_Telekom.pdf"
        store.update_path(rec.nc_path, new_path)
        self.assertIsNone(store.get_by_path(rec.nc_path))
        self.assertIsNotNone(store.get_by_path(new_path))

        embs = store.list_embeddings("gemini:gemini-embedding-001:4")
        self.assertEqual(len(embs), 1)
        self.assertEqual(embs[0][0], new_path)

        store.delete_by_path(new_path)
        self.assertEqual(store.count_documents(), 0)

    def test_upsert_strips_nul_bytes_for_postgres_safety(self):
        store = DocumentStore(database_url="", sqlite_path=self.db_path)
        store.upsert_document(
            DocumentRecord(
                nc_path="Dokumente/nul_test.pdf",
                text_snippet="Hallo\x00Welt\x00Test",
            )
        )
        rec = store.get_by_path("Dokumente/nul_test.pdf")
        self.assertEqual(rec.text_snippet, "HalloWeltTest")


class TestDuplicateDetector(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "dup.db")
        self.orig_values = {
            "DATABASE_URL": Config.DATABASE_URL,
            "DUPLICATE_DB_PATH": Config.DUPLICATE_DB_PATH,
            "ENABLE_DUPLICATE_CHECK": Config.ENABLE_DUPLICATE_CHECK,
            "ENABLE_EMBEDDING_SEARCH": Config.ENABLE_EMBEDDING_SEARCH,
            "DUPLICATE_AI_VERIFY": Config.DUPLICATE_AI_VERIFY,
            "EMBEDDING_SIMILARITY_THRESHOLD": Config.EMBEDDING_SIMILARITY_THRESHOLD,
            "AI_PROVIDER": Config.AI_PROVIDER,
            "GEMINI_EMBEDDING_MODEL": Config.GEMINI_EMBEDDING_MODEL,
            "EMBEDDING_DIM": Config.EMBEDDING_DIM,
        }
        Config.DATABASE_URL = ""
        Config.DUPLICATE_DB_PATH = self.db_path
        Config.ENABLE_DUPLICATE_CHECK = True
        Config.ENABLE_EMBEDDING_SEARCH = True
        Config.DUPLICATE_AI_VERIFY = True
        Config.EMBEDDING_SIMILARITY_THRESHOLD = 0.90
        Config.AI_PROVIDER = "gemini"
        Config.GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
        Config.EMBEDDING_DIM = 4

        DocumentStore.reset_instance()
        self.store = DocumentStore(database_url="", sqlite_path=self.db_path)
        self.detector = DuplicateDetector(store=self.store)

    def tearDown(self):
        for k, v in self.orig_values.items():
            setattr(Config, k, v)
        DocumentStore.reset_instance()
        self.tmp_dir.cleanup()

    def test_empty_text_guard(self):
        self.assertIsNone(DuplicateDetector.compute_text_sha256("Kurz"))
        long_text = "Rechnung Telekom Deutschland GmbH Rechnungsnummer 123456 Betrag 39,95 EUR"
        h1 = DuplicateDetector.compute_text_sha256(long_text)
        h2 = DuplicateDetector.compute_text_sha256("  " + long_text.upper().replace(" ", "\n") + "  ")
        self.assertIsNotNone(h1)
        self.assertEqual(h1, h2)

    def test_stage1_raw_hash_and_stale_cleanup(self):
        sample_pdf = os.path.join(self.tmp_dir.name, "doc.pdf")
        with open(sample_pdf, "wb") as f:
            f.write(b"%PDF-1.4 dummy content")

        raw_hash = DuplicateDetector.compute_file_sha256(sample_pdf)
        self.store.upsert_document(DocumentRecord(nc_path="Dokumente/old.pdf", raw_sha256=raw_hash))

        nc_live = MagicMock()
        nc_live.file_exists.return_value = True
        _, match = self.detector.check_before_ocr(nc_live, sample_pdf)
        self.assertTrue(match.is_duplicate)
        self.assertEqual(match.match_stage, "raw_sha256")
        self.assertEqual(match.matched_path, "Dokumente/old.pdf")

        # Wenn Datei in Nextcloud manuell gelöscht wurde -> DB bereinigen, kein False Positive
        nc_deleted = MagicMock()
        nc_deleted.file_exists.return_value = False
        _, match_stale = self.detector.check_before_ocr(nc_deleted, sample_pdf)
        self.assertFalse(match_stale.is_duplicate)
        self.assertEqual(self.store.count_documents(), 0)

    def test_stage3_and_4_embedding_with_ai_verification(self):
        existing_text = (
            "Telekom Rechnung März 2025 Rechnungsnummer 100451 Zeitraum 01.03.2025 bis 31.03.2025 "
            "Gesamtbetrag 39,95 EUR"
        )
        self.detector.index_document(
            nc_path="Dokumente/Telekom/2025-03_Telekom_Rechnung.pdf",
            raw_sha256="raw-1",
            ocr_sha256=None,
            text=existing_text,
            text_sha256=DuplicateDetector.compute_text_sha256(existing_text),
            embedding_vec=[0.99, 0.1, 0.0, 0.0],
            etag="e1",
        )

        nc_client = MagicMock()
        nc_client.file_exists.return_value = True

        # Fall A: Folgerechnung (hohe Embedding-Ähnlichkeit, aber andere Rechnungsnummer -> KEIN Duplikat)
        april_text = (
            "Telekom Rechnung April 2025 Rechnungsnummer 100892 Zeitraum 01.04.2025 bis 30.04.2025 "
            "Gesamtbetrag 39,95 EUR"
        )
        classifier = MagicMock()
        classifier.get_embedding.return_value = [0.985, 0.12, 0.0, 0.0]
        classifier.verify_duplicate.return_value = DuplicateCheckResult(
            is_duplicate=False,
            reasoning="Abweichende Rechnungsnummer (100892 vs 100451) und Zeitraum April.",
        )

        _, _, _, match_april = self.detector.check_after_ocr(nc_client, classifier, april_text)
        self.assertFalse(match_april.is_duplicate)
        classifier.verify_duplicate.assert_called_once()

        # Fall B: Verrauschter Zweitscan der März-Rechnung -> KI bestätigt Duplikat
        march_rescan = (
            "Telek0m Rechnung März 2025 Rechnungsnummer 100451 Zeitraum O1.03.2025 bis 31.03.2025 "
            "Gesamtbetrag 39,95 EUR"
        )
        classifier.verify_duplicate.reset_mock()
        classifier.verify_duplicate.return_value = DuplicateCheckResult(
            is_duplicate=True,
            reasoning="Identische Rechnungsnummer 100451, gleicher Zeitraum und Betrag.",
        )
        _, _, _, match_rescan = self.detector.check_after_ocr(nc_client, classifier, march_rescan)
        self.assertTrue(match_rescan.is_duplicate)
        self.assertEqual(match_rescan.match_stage, "embedding_ai")
        self.assertEqual(match_rescan.matched_path, "Dokumente/Telekom/2025-03_Telekom_Rechnung.pdf")

    def test_reindex_incremental(self):
        # Vorhandener veralteter Eintrag + unveränderter Eintrag
        self.store.upsert_document(DocumentRecord(nc_path="Dokumente/geloescht.pdf", etag="old"))
        self.store.upsert_document(DocumentRecord(nc_path="Dokumente/unveraendert.pdf", etag="etag-same"))

        nc_client = MagicMock()
        nc_client.list_all_pdfs.return_value = [
            {"path": "Dokumente/unveraendert.pdf", "etag": "etag-same", "size": 100},
            {"path": "Dokumente/neu.pdf", "etag": "etag-new", "size": 200},
        ]

        def fake_download(nc_path, dest):
            with open(dest, "wb") as f:
                f.write(b"%PDF-1.4 sample")

        nc_client.download_file.side_effect = fake_download

        with patch("duplicate_detector.OCRProcessor.extract_text", return_value="Genug Text für eine echte Indizierung eines Rechnungsdokuments 2025."):
            summary = self.detector.reindex_target_folder(nc_client, classifier=None)

        self.assertEqual(summary["indexed"], 1)
        self.assertEqual(summary["skipped_unchanged"], 1)
        self.assertEqual(summary["removed_stale"], 1)
        self.assertEqual(summary["errors"], 0)
        self.assertIsNone(self.store.get_by_path("Dokumente/geloescht.pdf"))
        self.assertIsNotNone(self.store.get_by_path("Dokumente/neu.pdf"))

    def test_reindex_backfills_missing_embeddings_without_redownload(self):
        self.store.upsert_document(
            DocumentRecord(
                nc_path="Dokumente/ohne_emb.pdf",
                etag="etag-ok",
                text_sha256="txt-hash-1",
                text_snippet="Genug Text für ein nachträgliches Embedding ohne Download",
                embedding_model=None,
                embedding=None,
            )
        )
        nc_client = MagicMock()
        nc_client.list_all_pdfs.return_value = [
            {"path": "Dokumente/ohne_emb.pdf", "etag": "etag-ok", "size": 100},
        ]
        classifier = MagicMock()
        classifier.get_embedding.return_value = [0.5, 0.5, 0.5, 0.5]

        with patch("time.sleep"):
            summary = self.detector.reindex_target_folder(nc_client, classifier=classifier)

        nc_client.download_file.assert_not_called()
        self.assertEqual(summary["backfilled_embeddings"], 1)
        self.assertEqual(summary["skipped_unchanged"], 0)
        updated = self.store.get_by_path("Dokumente/ohne_emb.pdf")
        self.assertIsNotNone(updated.embedding)
        self.assertEqual(updated.embedding_model, Config.get_active_embedding_model())

    def test_gemini_embedding_retries_on_429_and_truncates_to_3000_chars(self):
        fake_client = MagicMock()
        fake_resp = MagicMock()
        fake_emb = MagicMock()
        fake_emb.values = [0.1, 0.2, 0.3, 0.4]
        fake_resp.embeddings = [fake_emb]

        fake_client.models.embed_content.side_effect = [
            RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 14.5s."),
            fake_resp,
        ]

        clf = object.__new__(GeminiClassifier)
        clf.client = fake_client
        clf.model = "gemini-2.5-flash"

        with patch("time.sleep") as mock_sleep:
            vec = clf.get_embedding("A" * 5000)

        self.assertEqual(vec, [0.1, 0.2, 0.3, 0.4])
        mock_sleep.assert_called_once_with(16.5)
        called_contents = fake_client.models.embed_content.call_args.kwargs["contents"]
        self.assertEqual(len(called_contents), 3000)


class TestServicePipeline(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "svc.db")
        self.orig = {
            "DATABASE_URL": Config.DATABASE_URL,
            "DUPLICATE_DB_PATH": Config.DUPLICATE_DB_PATH,
            "REDIS_URL": Config.REDIS_URL,
            "ENABLE_DUPLICATE_CHECK": Config.ENABLE_DUPLICATE_CHECK,
            "DUPLICATE_ACTION": Config.DUPLICATE_ACTION,
            "DUPLICATE_FOLDER": Config.DUPLICATE_FOLDER,
            "ENABLE_EMBEDDING_SEARCH": Config.ENABLE_EMBEDDING_SEARCH,
            "TELEGRAM_BOT_TOKEN": Config.TELEGRAM_BOT_TOKEN,
        }
        Config.DATABASE_URL = ""
        Config.DUPLICATE_DB_PATH = self.db_path
        Config.REDIS_URL = ""
        Config.ENABLE_DUPLICATE_CHECK = True
        Config.DUPLICATE_ACTION = "move"
        Config.DUPLICATE_FOLDER = "/Duplikate"
        Config.ENABLE_EMBEDDING_SEARCH = False
        Config.TELEGRAM_BOT_TOKEN = ""

        CacheService.reset_instance()
        DocumentStore.reset_instance()

    def tearDown(self):
        for k, v in self.orig.items():
            setattr(Config, k, v)
        CacheService.reset_instance()
        DocumentStore.reset_instance()
        self.tmp_dir.cleanup()

    def test_process_document_detects_second_upload_as_duplicate(self):
        fake_pdf_bytes = b"%PDF-1.4 identical test invoice bytes"
        existing_in_nc = {"Posteingang/rechnung1.pdf", "Posteingang/rechnung2.pdf"}

        nc_mock = MagicMock()
        nc_mock.file_exists.side_effect = lambda p: p.strip("/") in existing_in_nc
        nc_mock.get_file_etag.return_value = "etag-123"
        nc_mock.get_folder_structure_and_samples.return_value = {"/Dokumente/Rechnungen": []}

        def fake_download(nc_path, local_dest):
            with open(local_dest, "wb") as f:
                f.write(fake_pdf_bytes)
            return local_dest

        def fake_move(src, dst):
            existing_in_nc.discard(src.strip("/"))
            existing_in_nc.add(dst.strip("/"))
            return True, dst.strip("/")

        nc_mock.download_file.side_effect = fake_download
        nc_mock.move_file.side_effect = fake_move

        classifier_mock = MagicMock()
        classifier_mock.classify_document.return_value = ClassificationResult(
            target_folder="/Dokumente/Rechnungen",
            suggested_filename="2025-03_Test_Rechnung.pdf",
            reasoning="Testrechnung",
        )

        with patch("services.NextcloudClient", return_value=nc_mock), \
             patch("services.NextcloudClient.normalize_inbox_path", side_effect=lambda p, u=None: p.strip("/")), \
             patch("services.get_ai_classifier", return_value=classifier_mock), \
             patch("services.OCRProcessor.ensure_ocr", side_effect=lambda inp, out: (inp, "Rechnungstext über 50 Zeichen für Testzwecke der Duplikatserkennung.")):

            res1 = DocumentSorterService.process_document("Posteingang/rechnung1.pdf")
            self.assertEqual(res1.status, "success")
            self.assertEqual(res1.target_path, "Dokumente/Rechnungen/2025-03_Test_Rechnung.pdf")

            res2 = DocumentSorterService.process_document("Posteingang/rechnung2.pdf")
            self.assertEqual(res2.status, "duplicate")
            self.assertEqual(res2.duplicate_of, "Dokumente/Rechnungen/2025-03_Test_Rechnung.pdf")
            self.assertEqual(res2.target_path, "Duplikate/rechnung2.pdf")

    def test_duplicate_actions_skip_and_delete_and_inflight_lock(self):
        fake_pdf_bytes = b"%PDF-1.4 duplicate action bytes"
        existing_in_nc = {"Posteingang/dup_skip.pdf", "Posteingang/dup_del.pdf", "Dokumente/orig.pdf"}

        store = DocumentStore.get_instance()
        raw_h = __import__("hashlib").sha256(fake_pdf_bytes).hexdigest()
        store.upsert_document(DocumentRecord(nc_path="Dokumente/orig.pdf", raw_sha256=raw_h))

        nc_mock = MagicMock()
        nc_mock.file_exists.side_effect = lambda p: p.strip("/") in existing_in_nc
        nc_mock.delete_file.side_effect = lambda p: existing_in_nc.discard(p.strip("/")) or True

        def fake_download(nc_path, local_dest):
            with open(local_dest, "wb") as f:
                f.write(fake_pdf_bytes)
            return local_dest

        nc_mock.download_file.side_effect = fake_download

        with patch("services.NextcloudClient", return_value=nc_mock), \
             patch("services.NextcloudClient.normalize_inbox_path", side_effect=lambda p, u=None: p.strip("/")), \
             patch("services.get_ai_classifier", return_value=MagicMock()):

            Config.DUPLICATE_ACTION = "skip"
            res_skip = DocumentSorterService.process_document("Posteingang/dup_skip.pdf")
            self.assertEqual(res_skip.status, "duplicate")
            self.assertIsNone(res_skip.target_path)
            self.assertIn("Posteingang/dup_skip.pdf", existing_in_nc)

            Config.DUPLICATE_ACTION = "delete"
            res_del = DocumentSorterService.process_document("Posteingang/dup_del.pdf")
            self.assertEqual(res_del.status, "duplicate")
            self.assertNotIn("Posteingang/dup_del.pdf", existing_in_nc)

            # Inflight Lock aktiv -> wird übersprungen
            CacheService.get_instance().acquire_inflight_lock("Posteingang/locked.pdf", ttl=60)
            res_locked = DocumentSorterService.process_document("Posteingang/locked.pdf")
            self.assertEqual(res_locked.status, "skipped")


if __name__ == "__main__":
    unittest.main()
