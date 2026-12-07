import os
import re
import abc
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
from config import Config

logger = logging.getLogger("ai_classifier")

def sanitize_filename(filename: str, fallback: str = "dokument.pdf") -> str:
    """Bereinigt den Dateinamen von ungültigen Zeichen und erzwingt .pdf Endung."""
    if not filename:
        return fallback
    # Nur Dateinamen-Teil ohne Ordnerpfade zulassen
    base_name = os.path.basename(filename.replace("\\", "/"))
    # Ungültige Zeichen für Dateisysteme & WebDAV entfernen
    cleaned = re.sub(r'[\\/:*?"<>|]', '_', base_name).strip()
    cleaned = re.sub(r'\s+', '_', cleaned)
    cleaned = re.sub(r'_+', '_', cleaned)
    
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned

def sanitize_target_folder(folder: str, default_root: str = Config.TARGET_ROOT_FOLDER) -> str:
    """Stellt sicher, dass der Zielordner mit / beginnt und sauber formatiert ist."""
    if not folder or not folder.strip():
        return default_root
    cleaned = folder.strip()
    if not cleaned.startswith("/"):
        cleaned = "/" + cleaned
    return cleaned.rstrip("/")

class ClassificationResult(BaseModel):
    target_folder: str = Field(
        description="Der am besten passende Zielordner aus der Ordnerstruktur ODER ein neu empfohlener Unterordner."
    )
    fallback_folder: str = Field(
        default="",
        description="Ein bereits existierender Ausweichordner aus der Ordnerliste, falls der neue Zielordner nicht erstellt wird."
    )
    suggested_filename: str = Field(
        description="Der neu formatierte Dateiname im Format YYYY-MM_Absender_Typ.pdf."
    )
    reasoning: str = Field(
        default="Dokumenten-Klassifizierung",
        description="Kurze Begründung für die Einsortierung."
    )
    is_new_folder: bool = Field(
        default=False,
        description="True, wenn target_folder ein neu vorgeschlagener Ordner ist, der noch nicht in Nextcloud existiert."
    )
    files_to_relocate: List[str] = Field(
        default_factory=list,
        description="Liste existierender Dateipfade (z.B. aus der Beispielsliste), die ebenfalls in den neuen Ordner umsortiert werden sollten."
    )

    def sanitize(self, original_filename: str) -> "ClassificationResult":
        self.suggested_filename = sanitize_filename(self.suggested_filename, fallback=original_filename)
        self.target_folder = sanitize_target_folder(self.target_folder)
        if self.fallback_folder:
            self.fallback_folder = sanitize_target_folder(self.fallback_folder)
        else:
            parent_dir = os.path.dirname(self.target_folder)
            self.fallback_folder = sanitize_target_folder(parent_dir)
        return self

class DuplicateCheckResult(BaseModel):
    is_duplicate: bool = Field(
        default=False,
        description="True nur dann, wenn beide Texte offensichtlich dasselbe Dokument darstellen (z. B. erneuter Scan)."
    )
    reasoning: str = Field(
        default="",
        description="Kurze Begründung für die Duplikat-Entscheidung."
    )


class BaseAIClassifier(abc.ABC):
    """Abstrakte Basisklasse für KI-Dokumenten-Klassifizierer."""

    @abc.abstractmethod
    def classify_document(
        self, 
        document_text: str, 
        current_filename: str, 
        folder_structure: Dict[str, List[str]]
    ) -> ClassificationResult:
        pass

    def get_embedding(self, text: str) -> Optional[List[float]]:
        """Erstellt einen Embedding-Vektor für den Dokumententext (optional je Provider)."""
        return None

    @abc.abstractmethod
    def verify_duplicate(
        self,
        new_text: str,
        candidate_text: str,
        candidate_path: str,
    ) -> DuplicateCheckResult:
        """Prüft semantisch, ob zwei ähnliche Texte dasselbe Dokument (z. B. Zweitscan) sind."""
        pass

    def _build_duplicate_prompt(self, new_text: str, candidate_text: str, candidate_path: str) -> str:
        return f"""
Prüfe, ob das NEUE Dokument ein echtes Duplikat (z. B. erneuter Scan oder Kopie mit leichten OCR-Abweichungen) des BESTEHENDEN Dokuments '{candidate_path}' ist.

WICHTIGE REGELN (sehr streng!):
- Gib 'is_duplicate': true NUR dann zurück, wenn es sich um EXAKT DASSELBE Dokument handelt (z. B. gleicher Vorgang, gleiches Datum, gleiche Rechnungs-/Belegnummer, gleicher Betrag, nur leichte OCR-/Formatierungsunterschiede).
- Gib 'is_duplicate': false zurück, wenn es eine neue/andere Rechnung, Mahnung, ein Folgeschreiben oder ein Kontoauszug mit abweichendem Datum, Zeitraum, Rechnungsnummer, Aktenzeichen oder Betrag ist!
- Im Zweifel immer 'is_duplicate': false wählen.

NEUES DOKUMENT:
---
{new_text[:3500]}
---

BESTEHENDES DOKUMENT ({candidate_path}):
---
{candidate_text[:3500]}
---

Antworte als JSON mit Feldern 'is_duplicate' (boolean) und 'reasoning' (string).
"""

    def _build_folder_overview(self, folder_structure: Dict[str, List[str]]) -> str:
        folder_overview_lines = []
        for folder_path, sample_files in folder_structure.items():
            samples = sample_files[:3] if sample_files else []
            samples_str = ", ".join(samples) if samples else "keine"
            folder_overview_lines.append(f"- {folder_path} (Beispiele: {samples_str})")
        return "\n".join(folder_overview_lines)

    def _build_prompt(
        self, 
        document_text: str, 
        current_filename: str, 
        folder_structure: Dict[str, List[str]], 
        max_text_len: int = 6000
    ) -> str:
        folder_overview = self._build_folder_overview(folder_structure)
        allow_new_str = "AKTIVIERT" if Config.ALLOW_NEW_FOLDERS else "DEAKTIVIERT"

        return f"""
Sortiere dieses Dokument in die Nextcloud-Ordnerstruktur unter '{Config.TARGET_ROOT_FOLDER}' ein.

Aktueller Dateiname: {current_filename}

Verfügbare Zielordner:
{folder_overview}

Dokumententext (OCR):
---
{document_text[:max_text_len]}
---

Regeln:
1. Wähle den am besten passenden Zielordner aus der Liste oben.
2. Ordner-Neuerstellung ist: {allow_new_str}.
   - Falls AKTIVIERT und kein bestehender Ordner genau passt, darfst du einen neuen spezifischen Unterordner (z.B. '/Dokumente/Versicherungen/Zahnzusatz') vorschlagen. Setze dann 'is_new_folder': true.
   - Wenn du einen neuen Ordner vorschlägst, nenne in 'fallback_folder' den am besten passenden bereits EXISTIERENDEN Ordner aus der Liste oben.
   - Wenn du einen neuen Ordner vorschlägst, gib in 'files_to_relocate' vorhandene Dateipfade aus den Beispielen oben an, die auch in diesen neuen Ordner verschoben werden sollten.
   - Falls ein bestehender Ordner gut passt oder DEAKTIVIERT ist, wähle einen bestehenden Ordner aus der Liste und setze 'is_new_folder': false und 'files_to_relocate': [].
3. Generiere einen Dateinamen im Format 'YYYY-MM_Absender_Typ.pdf' (z.B. '2024-05_Lidl_Gutschein.pdf'). Verwende kurze Firmennamen ohne GmbH/AG.
4. Gib das Ergebnis als JSON zurück (Format: target_folder, fallback_folder, suggested_filename, reasoning, is_new_folder, files_to_relocate).
"""

class GeminiClassifier(BaseAIClassifier):
    """Modul zur Dokumenten-Klassifizierung mittels Google Gemini API."""

    def __init__(self):
        if not Config.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY ist nicht in der Konfiguration vorhanden.")
        from google import genai
        self.genai = genai
        self.client = genai.Client(api_key=Config.GEMINI_API_KEY)
        self.model = Config.GEMINI_MODEL

    def classify_document(
        self, 
        document_text: str, 
        current_filename: str, 
        folder_structure: Dict[str, List[str]]
    ) -> ClassificationResult:
        from google.genai import types
        prompt = self._build_prompt(document_text, current_filename, folder_structure, max_text_len=6000)

        logger.info(f"Sende Anfrage an Google Gemini ({self.model})...")
        
        import time
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ClassificationResult,
                        temperature=0.1,
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)
                    )
                )
                
                result_json = response.text
                result = ClassificationResult.model_validate_json(result_json).sanitize(current_filename)
                logger.info(f"Gemini Ergebnis: Ordner='{result.target_folder}' (is_new={result.is_new_folder}), Name='{result.suggested_filename}'")
                logger.info(f"KI-Begründung: {result.reasoning}")
                return result

            except Exception as e:
                err_str = str(e)
                if ("503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str) and attempt < max_retries:
                    logger.warning(f"Gemini Server kurzzeitig überlastet (Versuch {attempt}/{max_retries}). Warte 120s (2 Min.) und versuche erneut...")
                    time.sleep(120)
                    continue

                logger.error(f"Fehler bei der Anfrage an Gemini: {e}")
                return ClassificationResult(
                    target_folder=Config.TARGET_ROOT_FOLDER,
                    suggested_filename=current_filename,
                    reasoning=f"Fehler bei Gemini-Klassifizierung: {str(e)}"
                ).sanitize(current_filename)

    def get_embedding(self, text: str) -> Optional[List[float]]:
        if not text or not text.strip():
            return None
        import time
        from google.genai import types

        # Kompakter Ausschnitt (~750-900 Tokens) schont das Free-Tier-TPM-Limit (30.000 Tokens/Min)
        snippet = text[:3000]
        max_retries = 4

        for attempt in range(1, max_retries + 1):
            try:
                response = self.client.models.embed_content(
                    model=Config.GEMINI_EMBEDDING_MODEL,
                    contents=snippet,
                    config=types.EmbedContentConfig(output_dimensionality=Config.EMBEDDING_DIM),
                )
                if response.embeddings and response.embeddings[0].values:
                    return list(response.embeddings[0].values)
                return None
            except Exception as exc:
                err_str = str(exc)
                if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "503" in err_str or "UNAVAILABLE" in err_str) and attempt < max_retries:
                    delay_match = re.search(r"retry in (\d+(?:\.\d+)?)s|retryDelay['\"]?:\s*['\"]?(\d+)s", err_str, re.IGNORECASE)
                    wait_sec = float(delay_match.group(1) or delay_match.group(2)) + 2.0 if delay_match else float(15 * attempt)
                    wait_sec = min(max(wait_sec, 5.0), 65.0)
                    logger.warning(
                        f"Gemini Embedding Rate-Limit ({Config.GEMINI_EMBEDDING_MODEL}, Versuch {attempt}/{max_retries}). "
                        f"Warte {wait_sec:.1f}s..."
                    )
                    time.sleep(wait_sec)
                    continue
                logger.warning(f"Gemini Embedding fehlgeschlagen ({Config.GEMINI_EMBEDDING_MODEL}): {exc}")
                return None
        return None

    def verify_duplicate(
        self,
        new_text: str,
        candidate_text: str,
        candidate_path: str,
    ) -> DuplicateCheckResult:
        from google.genai import types
        prompt = self._build_duplicate_prompt(new_text, candidate_text, candidate_path)
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=DuplicateCheckResult,
                    temperature=0.0,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                ),
            )
            return DuplicateCheckResult.model_validate_json(response.text)
        except Exception as exc:
            logger.warning(f"Gemini Duplikat-Verifikation fehlgeschlagen: {exc}")
            return DuplicateCheckResult(is_duplicate=False, reasoning=f"Verifikationsfehler: {exc}")

class OllamaClassifier(BaseAIClassifier):
    """Modul zur Dokumenten-Klassifizierung mittels lokaler Ollama-Instanz."""

    def __init__(self):
        if not Config.OLLAMA_BASE_URL:
            raise ValueError("OLLAMA_BASE_URL ist nicht in der Konfiguration vorhanden.")
        self.base_url = Config.OLLAMA_BASE_URL
        self.model = Config.OLLAMA_MODEL
        self.api_key = Config.OLLAMA_API_KEY

    def classify_document(
        self, 
        document_text: str, 
        current_filename: str, 
        folder_structure: Dict[str, List[str]]
    ) -> ClassificationResult:
        import requests
        prompt = self._build_prompt(document_text, current_filename, folder_structure, max_text_len=3500)

        json_schema = ClassificationResult.model_json_schema()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system", 
                    "content": "Du bist ein präziser Assistent zur Dokumentenklassifizierung. Antworte AUSSCHLIESSLICH mit dem geforderten JSON-Objekt."
                },
                {"role": "user", "content": prompt}
            ],
            "format": json_schema,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 250
            }
        }

        logger.info(f"Ollama Dokumententext-Länge: {len(document_text)} Zeichen. Ausschnitt: {repr(document_text[:150])}")
        logger.info(f"Sende Anfrage an lokale KI (Ollama model={self.model} url={self.base_url} timeout={Config.OLLAMA_TIMEOUT}s)...")
        try:
            res = requests.post(url, json=payload, headers=headers, timeout=Config.OLLAMA_TIMEOUT)
            if res.status_code == 400 and "format" in res.text.lower():
                logger.warning("Ollama akzeptierte kein JSON-Schema in 'format'. Wechsle auf 'format': 'json'.")
                payload["format"] = "json"
                res = requests.post(url, json=payload, headers=headers, timeout=Config.OLLAMA_TIMEOUT)

            if res.status_code != 200:
                raise Exception(f"Ollama API antwortete mit Status {res.status_code}: {res.text}")
            
            res_data = res.json()
            content = res_data.get("message", {}).get("content", "").strip()
            logger.info(f"Ollama Rohantwort ({len(content)} Zeichen): {content}")

            if content.startswith("```"):
                content = content.strip("`").removeprefix("json").strip()
            
            if not content or content == "{}":
                raise ValueError(f"Ollama hat ein leeres JSON-Objekt '{{}}' zurückgegeben (Modell: {self.model}).")

            # 1. Versuch: Strikte Pydantic Validierung
            try:
                result = ClassificationResult.model_validate_json(content).sanitize(current_filename)
            except Exception as parse_err:
                logger.warning(f"Pydantic Validierung fehlgeschlagen ({parse_err}). Versuche flexibles JSON-Parsing...")
                data = json.loads(content)
                tf = data.get("target_folder") or data.get("targetFolder") or data.get("folder") or Config.TARGET_ROOT_FOLDER
                fb = data.get("fallback_folder") or data.get("fallbackFolder") or Config.TARGET_ROOT_FOLDER
                sf = data.get("suggested_filename") or data.get("suggestedFilename") or data.get("filename") or current_filename
                re_val = data.get("reasoning") or data.get("reason") or "Klassifiziert durch lokale KI (Ollama)"
                is_new = bool(data.get("is_new_folder", False))
                relocate = data.get("files_to_relocate", [])
                if not isinstance(relocate, list):
                    relocate = []
                result = ClassificationResult(
                    target_folder=tf,
                    fallback_folder=fb,
                    suggested_filename=sf,
                    reasoning=re_val,
                    is_new_folder=is_new,
                    files_to_relocate=relocate
                ).sanitize(current_filename)

            if not result.reasoning:
                result.reasoning = "Klassifiziert durch lokale KI (Ollama)"
            logger.info(f"Ollama Ergebnis: Ordner='{result.target_folder}' (is_new={result.is_new_folder}), Name='{result.suggested_filename}'")
            return result

        except Exception as e:
            logger.error(f"Fehler bei der Anfrage an Ollama: {e}")
            return ClassificationResult(
                target_folder=Config.TARGET_ROOT_FOLDER,
                suggested_filename=current_filename,
                reasoning=f"Fehler bei Ollama-Klassifizierung: {str(e)}"
            ).sanitize(current_filename)

    def get_embedding(self, text: str) -> Optional[List[float]]:
        if not text or not text.strip():
            return None
        import requests
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        snippet = text[:6000]
        try:
            res = requests.post(
                f"{self.base_url}/api/embed",
                json={"model": Config.OLLAMA_EMBEDDING_MODEL, "input": snippet},
                headers=headers,
                timeout=Config.OLLAMA_TIMEOUT,
            )
            if res.status_code == 404:
                # Fallback für ältere Ollama-Versionen
                res = requests.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": Config.OLLAMA_EMBEDDING_MODEL, "prompt": snippet},
                    headers=headers,
                    timeout=Config.OLLAMA_TIMEOUT,
                )
            if res.status_code != 200:
                logger.warning(f"Ollama Embedding fehlgeschlagen ({res.status_code}): {res.text}")
                return None

            data = res.json()
            if isinstance(data.get("embeddings"), list) and data["embeddings"]:
                return [float(x) for x in data["embeddings"][0]]
            if isinstance(data.get("embedding"), list) and data["embedding"]:
                return [float(x) for x in data["embedding"]]
        except Exception as exc:
            logger.warning(f"Ollama Embedding Exception: {exc}")
        return None

    def verify_duplicate(
        self,
        new_text: str,
        candidate_text: str,
        candidate_path: str,
    ) -> DuplicateCheckResult:
        import requests
        prompt = self._build_duplicate_prompt(new_text, candidate_text, candidate_path)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Du prüfst Dokument-Duplikate. Antworte AUSSCHLIESSLICH mit JSON: {\"is_duplicate\": bool, \"reasoning\": string}.",
                },
                {"role": "user", "content": prompt},
            ],
            "format": DuplicateCheckResult.model_json_schema(),
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 150},
        }
        try:
            res = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                headers=headers,
                timeout=Config.OLLAMA_TIMEOUT,
            )
            if res.status_code == 400 and "format" in res.text.lower():
                payload["format"] = "json"
                res = requests.post(f"{self.base_url}/api/chat", json=payload, headers=headers, timeout=Config.OLLAMA_TIMEOUT)
            if res.status_code != 200:
                return DuplicateCheckResult(is_duplicate=False, reasoning=f"Ollama Status {res.status_code}")

            content = res.json().get("message", {}).get("content", "").strip()
            if content.startswith("```"):
                content = content.strip("`").removeprefix("json").strip()
            try:
                return DuplicateCheckResult.model_validate_json(content)
            except Exception:
                data = json.loads(content)
                return DuplicateCheckResult(
                    is_duplicate=bool(data.get("is_duplicate", False)),
                    reasoning=str(data.get("reasoning", "")),
                )
        except Exception as exc:
            logger.warning(f"Ollama Duplikat-Verifikation fehlgeschlagen: {exc}")
            return DuplicateCheckResult(is_duplicate=False, reasoning=f"Verifikationsfehler: {exc}")

def get_ai_classifier() -> BaseAIClassifier:
    """Factory-Funktion zur Auswahl des konfigurierten KI-Classifiers."""
    provider = Config.AI_PROVIDER.lower()
    if provider == "gemini":
        return GeminiClassifier()
    elif provider == "ollama":
        return OllamaClassifier()
    else:
        raise ValueError(f"Unbekannter AI_PROVIDER: '{Config.AI_PROVIDER}'. Erlaubt sind: gemini, ollama")

