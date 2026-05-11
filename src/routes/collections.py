import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from src.core.dependencies import get_qdrant_service
from src.models.collection import (
    CollectionCreateRequest,
    CollectionListResponse,
    UploadResponse,
)
from src.services.qdrant_service import QdrantService

router = APIRouter(prefix="/collections", tags=["collections"])
logger = logging.getLogger(__name__)

_ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf"}


@router.get("", response_model=CollectionListResponse)
def list_collections(
    qdrant: QdrantService = Depends(get_qdrant_service),
) -> CollectionListResponse:
    return CollectionListResponse(collections=qdrant.list_collections())


@router.post("", response_model=CollectionListResponse, status_code=201)
def create_collection(
    req: CollectionCreateRequest,
    qdrant: QdrantService = Depends(get_qdrant_service),
) -> CollectionListResponse:
    if qdrant.collection_exists(req.name):
        raise HTTPException(status_code=409, detail="Coleção já existe.")
    qdrant.create_collection(req.name, vector_size=req.vector_size)
    logger.info("Coleção criada via API", extra={"collection": req.name})
    return CollectionListResponse(collections=qdrant.list_collections())


@router.post("/{name}/documents", response_model=UploadResponse)
async def upload_document(
    name: str,
    file: UploadFile = File(...),
    qdrant: QdrantService = Depends(get_qdrant_service),
) -> UploadResponse:
    if not qdrant.collection_exists(name):
        raise HTTPException(status_code=404, detail="Coleção não encontrada.")

    filename = file.filename or "upload"
    suffix = Path(filename).suffix.lower()
    if suffix not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Tipo de arquivo não suportado: '{suffix}'. "
            f"Use: {', '.join(_ALLOWED_EXTENSIONS)}",
        )

    contents = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        chunks = qdrant.upload_file(name, tmp_path)
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="Arquivo não é texto UTF-8 válido.",
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    logger.info(
        "Documento indexado",
        extra={"collection": name, "file": filename, "chunks": chunks},
    )
    return UploadResponse(collection=name, chunks=chunks)
