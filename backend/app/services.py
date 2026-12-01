import logging
from threading import Lock

from fastapi import HTTPException

from .schemas import ChatRequest, ScreenRequest

logger = logging.getLogger(__name__)


def screen(request: ScreenRequest):
    try:
        from ml import carbonscope_ml as ml
    except ImportError:
        logger.exception("Could not load the screening module")
        raise HTTPException(503, "Install the ML dependencies on the server.") from None

    try:
        return ml.screen_land(**request.model_dump(exclude_none=True))
    except ml.ParcelValidationError as exc:
        raise HTTPException(400, exc.errors) from None
    except (ml.ModelNotAvailableError, ml.ModelFormatError, ml.FeatureMismatchError):
        logger.exception("The screening model is unavailable")
        raise HTTPException(503, "The land-cover model is missing or incompatible.") from None
    except ml.MLServiceError:
        logger.exception("Satellite screening failed")
        raise HTTPException(502, "Satellite screening failed. Please try again later.") from None


class ChatService:
    def __init__(self):
        self.pipeline = None
        self.lock = Lock()

    def __call__(self, request: ChatRequest):
        # The pipeline, embedder and LLM all initialize lazily. Serialize chat
        # calls for the single-process demo so concurrent requests share them.
        with self.lock:
            if self.pipeline is None:
                try:
                    from rag.carbonscope_rag import RAGPipeline

                    pipeline = RAGPipeline()
                    if pipeline.retriever.vector_store.count() == 0:
                        raise HTTPException(503, "Index the CCTS PDFs before using chat.")
                    self.pipeline = pipeline
                except HTTPException:
                    raise
                except Exception:
                    logger.exception("Could not initialize the document index")
                    raise HTTPException(503, "The document search service is unavailable.") from None
            try:
                return self.pipeline.query(request.question, history=[t.model_dump() for t in request.history])
            except Exception as exc:
                if isinstance(exc, RuntimeError) and str(exc).startswith("GROQ_API_KEY is not set"):
                    raise HTTPException(503, "Chat needs a Groq API key on the server.") from None
                logger.exception("CCTS chat failed")
                raise HTTPException(502, "Document search or answer generation failed. Please try again later.") from None
