
import os
import logging

from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from fastapi.concurrency import run_in_threadpool

from face_engine import FaceEngine


logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

engine = None

MAX_FILE_SIZE = 10 * 1024 * 1024

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png"
}

# Reference threshold only.
# Must be calibrated on your own representative dataset.
SIMILARITY_THRESHOLD = float(
    os.getenv("FACE_MATCH_THRESHOLD", "0.363")
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    global engine

    logger.info("Starting Face Comparison API")

    engine = FaceEngine()

    yield

    logger.info("Stopping Face Comparison API")

    engine = None


app = FastAPI(
    title="Face Comparison API",
    description="Lightweight YuNet and SFace comparison API",
    version="2.0.0",
    lifespan=lifespan
)


async def read_image(file: UploadFile):

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Only JPEG and PNG images are supported"
        )

    data = await file.read(MAX_FILE_SIZE + 1)

    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds 10 MB"
        )

    if not data:
        raise HTTPException(
            status_code=400,
            detail="Empty image"
        )

    return data


@app.get("/")
def home():

    return {
        "success": True,
        "message": "Face Comparison API is running",
        "version": "2.0.0"
    }


@app.get("/health")
def health():

    return {
        "success": True,
        "engine_loaded": engine is not None
    }


@app.post("/api/v1/face-match")
async def face_match(
    aadhaar_image: UploadFile = File(...),
    live_image: UploadFile = File(...)
):

    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Face engine is not ready"
        )

    try:

        aadhaar_data = await read_image(aadhaar_image)

        live_data = await read_image(live_image)

        score = await run_in_threadpool(
            engine.compare,
            aadhaar_data,
            live_data
        )

        # Similarity is a score, not an accuracy percentage.
        similarity_percentage = round(
            score * 100,
            2
        )

        is_match = score >= SIMILARITY_THRESHOLD

        return {
            "success": True,
            "similarity_score": score,
            "similarity_percentage": similarity_percentage,
            "score_type": "cosine_similarity",
            "threshold": SIMILARITY_THRESHOLD,
            "match": is_match,
            "result": (
                "SAME_PERSON"
                if is_match
                else "DIFFERENT_PERSON"
            ),
            "message": (
                "Score is above the configured threshold."
                if is_match
                else "Score is below the configured threshold."
            ),
            "decision_status": "PROVISIONAL_NOT_VALIDATED"
        }

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except HTTPException:
        raise

    except Exception:

        logger.exception("Face comparison failed")

        raise HTTPException(
            status_code=500,
            detail="Face comparison failed"
        )

    finally:

        await aadhaar_image.close()
        await live_image.close()