
import os
import logging

from contextlib import asynccontextmanager

from dotenv import load_dotenv

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    Depends,
    Request
)

from fastapi.responses import JSONResponse

from fastapi.exceptions import RequestValidationError

from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials
)

from fastapi.concurrency import run_in_threadpool

from starlette.exceptions import HTTPException as StarletteHTTPException

from face_engine import FaceEngine


# ==========================================
# LOAD ENVIRONMENT
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ENV_PATH = os.path.join(BASE_DIR, ".env")

load_dotenv(
    dotenv_path=ENV_PATH,
    override=True
)

API_BEARER_TOKEN = os.getenv(
    "API_BEARER_TOKEN",
    ""
).strip()

logger = logging.getLogger(__name__)

# logger.info("ENV FILE EXISTS: %s", os.path.isfile(ENV_PATH))
# logger.info("API TOKEN LOADED: %s", bool(API_BEARER_TOKEN))


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# ==========================================
# CONFIGURATION
# ==========================================

engine = None

# Maximum image size: 10 MB
MAX_FILE_SIZE = 10 * 1024 * 1024

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png"
}

# Fixed similarity threshold
SIMILARITY_THRESHOLD = 0.363

# Static Bearer token from .env
API_BEARER_TOKEN = os.getenv(
    "API_BEARER_TOKEN",
    ""
).strip()


# ==========================================
# BEARER AUTHENTICATION
# ==========================================

security = HTTPBearer(auto_error=False)


def verify_bearer_token(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):

    if not API_BEARER_TOKEN:

        raise HTTPException(
            status_code=500,
            detail="Authentication is not configured"
        )

    if credentials is None:

        raise HTTPException(
            status_code=401,
            detail="Missing Bearer token",
            headers={"WWW-Authenticate": "Bearer"}
        )

    if credentials.scheme.lower() != "bearer":

        raise HTTPException(
            status_code=401,
            detail="Invalid authentication scheme"
        )

    import hmac

    if not hmac.compare_digest(
        credentials.credentials,
        API_BEARER_TOKEN
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid Bearer token",
            headers={"WWW-Authenticate": "Bearer"}
        )

    return True


# ==========================================
# APPLICATION LIFESPAN
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    global engine

    logger.info("Starting Face Comparison API")

    engine = FaceEngine()

    logger.info("Face engine loaded successfully")

    yield

    logger.info("Stopping Face Comparison API")

    engine = None


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Face Comparison API",
    description="Lightweight YuNet and SFace comparison API",
    version="2.4.0",
    lifespan=lifespan
)


# ==========================================
# HTTP ERROR HANDLER
# ==========================================

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException
):

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "status_code": exc.status_code,
            "message": str(exc.detail)
        },
        headers=exc.headers
    )


# ==========================================
# VALIDATION ERROR HANDLER
# ==========================================

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):

    errors = []

    for error in exc.errors():

        errors.append({
            "field": ".".join(
                str(item) for item in error.get("loc", [])
            ),
            "message": error.get("msg", "Invalid value")
        })

    return JSONResponse(
        status_code=422,
        content={
            "success": False,
            "status_code": 422,
            "message": "Request validation failed",
            "errors": errors
        }
    )


# ==========================================
# GLOBAL SERVER ERROR HANDLER
# ==========================================

@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exc: Exception
):

    logger.exception(
        "Unexpected server error: %s",
        exc
    )

    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "status_code": 500,
            "message": "Internal server error"
        }
    )


# ==========================================
# IMAGE READING
# ==========================================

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


# ==========================================
# HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "success": True,
        "status_code": 200,
        "message": "Face Comparison API is running",
        "version": "2.4.0"
    }


# ==========================================
# HEALTH ENDPOINT
# ==========================================

@app.get("/health")
def health():

    return {
        "success": True,
        "status_code": 200,
        "engine_loaded": engine is not None
    }


# ==========================================
# FACE MATCH ENDPOINT
# ==========================================

@app.post(
    "/api/v1/face-match",
    dependencies=[Depends(verify_bearer_token)]
)
async def face_match(
    aadhaar_image: UploadFile = File(...),
    live_image: UploadFile = File(...)
):

    try:

        if engine is None:

            raise HTTPException(
                status_code=503,
                detail="Face engine is not ready"
            )

        # Read Aadhaar image
        aadhaar_data = await read_image(
            aadhaar_image
        )

        # Read live image
        live_data = await read_image(
            live_image
        )

        # Compare faces
        score = await run_in_threadpool(
            engine.compare,
            aadhaar_data,
            live_data
        )

        # Calculate similarity
        similarity_percentage = round(
            score * 100,
            2
        )

        is_match = score >= SIMILARITY_THRESHOLD

        return {
            "success": True,
            "status_code": 200,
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