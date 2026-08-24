import os
from pathlib import Path
from typing import List

class Settings:
    APP_NAME: str = "BrainTumorAI Medical Diagnostic Suite"
    APP_VERSION: str = "2.0.0"
    API_PREFIX: str = "/api"
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    DEBUG: bool = os.getenv("DEBUG", "False").lower() in ("true", "1", "t")
    
    # CORS
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://localhost:8000",
        "*"
    ]
    
    # Base Directory
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent.parent
    
    # Model Paths
    V1_MODEL_PATH: str = os.getenv(
        "V1_MODEL_PATH",
        str(BASE_DIR / "saved_models" / "convnext_tiny_brain_tumor_gpu.keras")
    )
    V2_MODEL_PATH: str = os.getenv(
        "V2_MODEL_PATH",
        str(BASE_DIR / "brain_tumor_ai_v2" / "models" / "multimodal" / "v2_best.keras")
    )
    
    # Database
    DATABASE_PATH: str = os.getenv(
        "DATABASE_PATH",
        str(BASE_DIR / "brain_tumor_ai_v2" / "app" / "backend" / "studies.db")
    )
    
    # RAG Knowledge Base
    KNOWLEDGE_BASE_DIR: str = os.getenv(
        "KNOWLEDGE_BASE_DIR",
        str(BASE_DIR / "brain_tumor_ai_v2")
    )

settings = Settings()
