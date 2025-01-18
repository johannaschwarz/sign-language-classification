import tempfile
from pathlib import Path
from typing import Annotated

from litestar import Litestar, post
from litestar.config.cors import CORSConfig
from litestar.datastructures import UploadFile
from litestar.enums import RequestEncodingType
from litestar.exceptions import HTTPException
from litestar.openapi.config import OpenAPIConfig
from litestar.openapi.plugins import ScalarRenderPlugin
from litestar.params import Body

from sldetection.model.inference import Inferrer

inferrer = Inferrer()


@post("/infer")
async def handle_file_upload(
    data: Annotated[UploadFile, Body(media_type=RequestEncodingType.MULTI_PART)],
) -> dict[str, list[tuple[str, float]]]:
    """
    Upload a file to infer sign language from.
    authors: Johanna Schwarz, Niklas Rousset
    """

    if data.content_type != "video/mp4":
        return HTTPException(detail="Only mp4 files are accepted", status_code=400)

    with tempfile.NamedTemporaryFile(suffix=".mp4") as temp:
        temp.write(await data.read())
        temp.flush()
        top_five = inferrer.inference_on_video(Path(temp.name))

    return {"top_five": top_five}


app = Litestar(
    route_handlers=[handle_file_upload],
    openapi_config=OpenAPIConfig(
        title="Sign Language Detection API",
        version="0.1.0",
        render_plugins=[ScalarRenderPlugin()],
    ),
    cors_config=CORSConfig(),
)
