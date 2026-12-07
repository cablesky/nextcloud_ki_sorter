import os
from dotenv import load_dotenv

# Load environment variables from .env file if available
load_dotenv()

class Config:
    # AI Provider Selection: gemini | ollama
    AI_PROVIDER: str = os.getenv("AI_PROVIDER", "gemini").lower()

    # Google Gemini Settings
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    # Ollama (Lokale KI) Settings
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    OLLAMA_API_KEY: str = os.getenv("OLLAMA_API_KEY", "")
    OLLAMA_TIMEOUT: int = int(os.getenv("OLLAMA_TIMEOUT", "180"))

    # Nextcloud Settings
    NEXTCLOUD_URL: str = os.getenv("NEXTCLOUD_URL", "https://nextcloud.example.com").rstrip("/")
    NEXTCLOUD_USER: str = os.getenv("NEXTCLOUD_USER", "")
    NEXTCLOUD_PASSWORD: str = os.getenv("NEXTCLOUD_PASSWORD", "")
    
    # Target root folder for organized documents (e.g. /Dokumente)
    TARGET_ROOT_FOLDER: str = os.getenv("TARGET_ROOT_FOLDER", "/Dokumente")
    
    # Inbox folder where raw PDFs are uploaded
    INBOX_FOLDER: str = os.getenv("INBOX_FOLDER", "/Posteingang")

    # Ordnererstellung & Umsortierung
    ALLOW_NEW_FOLDERS: bool = os.getenv("ALLOW_NEW_FOLDERS", "true").lower() == "true"
    MIN_DOCUMENTS_FOR_NEW_FOLDER: int = int(os.getenv("MIN_DOCUMENTS_FOR_NEW_FOLDER", "3"))
    AUTO_REORGANIZE_EXISTING: bool = os.getenv("AUTO_REORGANIZE_EXISTING", "true").lower() == "true"
    FOLDER_CACHE_TTL: int = int(os.getenv("FOLDER_CACHE_TTL", "60"))

    # Datenbank & Cache (PostgreSQL empfohlen; SQLite als automatischer Fallback)
    DATABASE_URL: str = os.getenv("DATABASE_URL", "").strip()
    DUPLICATE_DB_PATH: str = os.getenv("DUPLICATE_DB_PATH", "/app/data/documents.db").strip()
    REDIS_URL: str = os.getenv("REDIS_URL", "").strip()

    # Webhook-Verarbeitung
    ASYNC_PROCESSING: bool = os.getenv("ASYNC_PROCESSING", "true").lower() == "true"
    INFLIGHT_LOCK_TTL: int = int(os.getenv("INFLIGHT_LOCK_TTL", "300"))

    # Duplikatserkennung & Embeddings
    ENABLE_DUPLICATE_CHECK: bool = os.getenv("ENABLE_DUPLICATE_CHECK", "true").lower() == "true"
    DUPLICATE_ACTION: str = os.getenv("DUPLICATE_ACTION", "move").lower()  # move | skip | delete
    DUPLICATE_FOLDER: str = os.getenv("DUPLICATE_FOLDER", "/Duplikate").strip() or "/Duplikate"
    ENABLE_EMBEDDING_SEARCH: bool = os.getenv("ENABLE_EMBEDDING_SEARCH", "true").lower() == "true"
    GEMINI_EMBEDDING_MODEL: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
    OLLAMA_EMBEDDING_MODEL: str = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text").strip()
    EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "768"))
    EMBEDDING_SIMILARITY_THRESHOLD: float = float(os.getenv("EMBEDDING_SIMILARITY_THRESHOLD", "0.90"))
    DUPLICATE_AI_VERIFY: bool = os.getenv("DUPLICATE_AI_VERIFY", "true").lower() == "true"

    # Server settings
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    # Telegram Notification Settings
    TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
    TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "")

    @classmethod
    def get_active_embedding_model(cls) -> str:
        """Gibt den aktiven Embedding-Modellnamen passend zum AI_PROVIDER zurück."""
        if cls.AI_PROVIDER.lower() == "ollama":
            return f"ollama:{cls.OLLAMA_EMBEDDING_MODEL}"
        return f"gemini:{cls.GEMINI_EMBEDDING_MODEL}:{cls.EMBEDDING_DIM}"

    @classmethod
    def get_webdav_url(cls, user: str = None) -> str:
        username = user if user else cls.NEXTCLOUD_USER
        return f"{cls.NEXTCLOUD_URL}/remote.php/dav/files/{username}"

    @classmethod
    def validate(cls):
        errors = []
        provider = cls.AI_PROVIDER.lower()
        if provider == "gemini":
            if not cls.GEMINI_API_KEY:
                errors.append("GEMINI_API_KEY ist für AI_PROVIDER=gemini nicht gesetzt.")
        elif provider == "ollama":
            if not cls.OLLAMA_BASE_URL:
                errors.append("OLLAMA_BASE_URL ist für AI_PROVIDER=ollama nicht gesetzt.")
        else:
            errors.append(f"Unbekannter AI_PROVIDER '{cls.AI_PROVIDER}'. Erlaubte Werte: gemini, ollama.")

        if cls.DUPLICATE_ACTION not in ("move", "skip", "delete"):
            errors.append(f"Unbekannte DUPLICATE_ACTION '{cls.DUPLICATE_ACTION}'. Erlaubt: move, skip, delete.")

        if not cls.NEXTCLOUD_URL:
            errors.append("NEXTCLOUD_URL ist nicht gesetzt.")
        if not cls.NEXTCLOUD_USER:
            errors.append("NEXTCLOUD_USER ist nicht gesetzt.")
        if not cls.NEXTCLOUD_PASSWORD:
            errors.append("NEXTCLOUD_PASSWORD ist nicht gesetzt.")
        if errors:
            raise ValueError("Fehlende Konfigurationswerte: " + ", ".join(errors))
