"""
BrainTumorAI — FastAPI Main Application Entrypoint.
Production-grade asynchronous medical diagnostic API.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from brain_tumor_ai_v2.app.backend.config import settings
from brain_tumor_ai_v2.app.backend.database import init_db
from brain_tumor_ai_v2.app.backend.models_service import models_service
from brain_tumor_ai_v2.app.backend.routers import health, inference, rag, report

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Startup
    print("[*] Starting BrainTumorAI Backend Server...")
    init_db()
    models_service.initialize()
    yield
    # 2. Shutdown
    print("[*] Shutting down BrainTumorAI Backend Server...")

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Multimodal Brain Tumor MRI AI Diagnostic API powered by TensorFlow 2.21, GPU:0 Acceleration, and Medical Knowledge RAG.",
    lifespan=lifespan
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers under /api
app.include_router(health.router, prefix="/api")
app.include_router(inference.router, prefix="/api")
app.include_router(rag.router, prefix="/api")
app.include_router(report.router, prefix="/api")

@app.get("/")
async def root():
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "operational",
        "docs_url": "/docs",
        "health_check": "/api/health",
        "model_status": "/api/model-status",
        "disclaimer": "Research prototype — not a medical diagnosis."
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "brain_tumor_ai_v2.app.backend.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
