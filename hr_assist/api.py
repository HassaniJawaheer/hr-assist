import logging
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from hr_assist.config import Settings
from hr_assist.generation import Generator
from hr_assist.indexing import load_index
from hr_assist.ingest import ingest
from hr_assist.models import load_budget, load_embedding_model, load_reranker
from hr_assist.retrieval import Retriever
from hr_assist.schemas import AskRequest, AskResponse, ServiceError
from hr_assist.service import Assistant


def build_assistant(settings: Settings) -> Assistant:
    embedding_model = load_embedding_model(settings)
    budget = load_budget(settings, embedding_model)
    try:
        index = load_index(settings)
        logging.info("Index existant réutilisé.")
    except ValueError:
        logging.info("Index absent ou incompatible : reconstruction automatique.")
        ingest(settings, embedding_model=embedding_model, budget=budget)
        index = load_index(settings)
    reranker = load_reranker(settings)
    retriever = Retriever(settings, index, embedding_model, reranker, budget)
    return Assistant(retriever, Generator(settings))


def create_app(assistant_factory: Callable[[Settings], Assistant] = build_assistant) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = Settings()
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("openai").setLevel(logging.WARNING)
        try:
            assistant = assistant_factory(settings)
        except Exception as exc:
            logging.error("Démarrage impossible (%s). Vérifier les PDF, les modèles et la configuration.", type(exc).__name__)
            raise RuntimeError("Démarrage impossible. Vérifier les PDF, les modèles et la configuration.") from None
        app.state.assistant = assistant
        try:
            yield
        finally:
            assistant.generator.close()

    app = FastAPI(title="HR Assist", version="1.0.0", lifespan=lifespan,
                  description="Prototype RAG sur des fiches RH.")

    @app.exception_handler(ServiceError)
    async def service_error_handler(request: Request, exc: ServiceError):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": "Envoyer une question non vide de 2 000 caractères maximum."})

    @app.get("/health")
    def health():
        return {"status": "ok", "retrieval_ready": True,
                "generation_configured": app.state.assistant.generator.client is not None}

    @app.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest):
        try:
            return app.state.assistant.ask(payload.question)
        except ServiceError:
            raise
        except Exception as exc:
            logging.error("Échec du traitement (%s).", type(exc).__name__)
            raise ServiceError("Une erreur technique empêche le traitement de la question.", 500) from None

    return app


app = create_app()
