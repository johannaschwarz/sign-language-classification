import asyncio
import os
import tempfile
from enum import StrEnum
from pathlib import Path
from typing import Annotated

from litestar import Litestar, post, status_codes
from litestar.background_tasks import BackgroundTask
from litestar.config.cors import CORSConfig
from litestar.datastructures import UploadFile
from litestar.enums import RequestEncodingType
from litestar.exceptions import HTTPException
from litestar.openapi.config import OpenAPIConfig
from litestar.openapi.plugins import ScalarRenderPlugin
from litestar.params import Body
from litestar.response import File

from sldetection.model.inference import Inferrer

MODEL_BASE_PATH = Path("..", "models")


class LanguageModels(StrEnum):
    ASL = "asl"
    DGS = "dgs"


inferrers = {
    LanguageModels.ASL: Inferrer(MODEL_BASE_PATH / "asl_inference_model.json"),
    LanguageModels.DGS: Inferrer(MODEL_BASE_PATH / "dgs_inference_model.json"),
}


@post("/infer", sync_to_thread=True)
def handle_file_upload(
    data: Annotated[UploadFile, Body(media_type=RequestEncodingType.MULTI_PART)],
    language: LanguageModels,
) -> dict[str, list[tuple[str, float]]]:
    """
    Upload a file to infer sign language from.
    authors: Johanna Schwarz, Niklas Rousset
    """
    inferrer = inferrers[language]

    if data.content_type != "video/mp4":
        return HTTPException(
            detail="Only mp4 files are accepted",
            status_code=status_codes.HTTP_400_BAD_REQUEST,
        )

    with tempfile.NamedTemporaryFile(suffix=".mp4") as temp:
        temp.write(asyncio.run(data.read()))
        temp.flush()
        top_five = inferrer.inference_on_video(Path(temp.name))

    return {"top_five": top_five}


@post("/draw_landmarks", sync_to_thread=True)
def handle_file_upload_with_landmarks(
    data: Annotated[UploadFile, Body(media_type=RequestEncodingType.MULTI_PART)],
    language: LanguageModels,
) -> File:
    """
    Upload a file to infer sign language from and return the video with landmarks drawn on.
    authors: Johanna Schwarz
    """
    inferrer = inferrers[language]

    if data.content_type != "video/mp4":
        return HTTPException(
            detail="Only mp4 files are accepted",
            status_code=status_codes.HTTP_400_BAD_REQUEST,
        )

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp:
        temp.write(asyncio.run(data.read()))
        temp.flush()
        video_with_landmarks_path = inferrer.draw_landmarks_on_video(Path(temp.name))

    def cleanup(file_path: str):
        os.remove(file_path)

    return File(
        video_with_landmarks_path,
        media_type="video/mp4",
        filename=data.filename + "video_with_landmarks.mp4",
        background=BackgroundTask(cleanup, video_with_landmarks_path),
    )


app = Litestar(
    route_handlers=[handle_file_upload, handle_file_upload_with_landmarks],
    openapi_config=OpenAPIConfig(
        title="Sign Language Detection API",
        version="0.1.0",
        render_plugins=[ScalarRenderPlugin()],
    ),
    cors_config=CORSConfig(),
)
