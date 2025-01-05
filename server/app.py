import tempfile
from pathlib import Path
from typing import Annotated

from litestar import Litestar, MediaType, post
from litestar.config.cors import CORSConfig
from litestar.datastructures import UploadFile
from litestar.enums import RequestEncodingType
from litestar.openapi.config import OpenAPIConfig
from litestar.openapi.plugins import ScalarRenderPlugin
from litestar.params import Body
from litestar.status_codes import HTTP_400_BAD_REQUEST
from sldetection.model.inference import Inferrer

inferrer = Inferrer()


@post("/infer", media_type=MediaType.TEXT)
async def handle_file_upload(
    data: Annotated[UploadFile, Body(media_type=RequestEncodingType.MULTI_PART)],
) -> str:
    """
    Upload a file to infer sign language from.
    authors: Johanna Schwarz, Niklas Rousset
    """

    if data.content_type != "video/mp4":
        return "Only mp4 files are accepted", HTTP_400_BAD_REQUEST

    with tempfile.NamedTemporaryFile() as temp:
        temp.write(await data.read())
        gloss = inferrer.inference_on_video(Path(temp.name))

    return gloss


app = Litestar(
    route_handlers=[handle_file_upload],
    openapi_config=OpenAPIConfig(
        title="Sign Language Detection API",
        version="0.1.0",
        render_plugins=[ScalarRenderPlugin()],
    ),
    cors_config=CORSConfig(),
)
