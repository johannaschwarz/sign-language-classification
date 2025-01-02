from typing import Annotated

from litestar import Litestar, MediaType, post
from litestar.config.cors import CORSConfig
from litestar.datastructures import UploadFile
from litestar.enums import RequestEncodingType
from litestar.openapi.config import OpenAPIConfig
from litestar.openapi.plugins import ScalarRenderPlugin
from litestar.params import Body


@post("/infer", media_type=MediaType.TEXT)
async def handle_file_upload(
    data: Annotated[UploadFile, Body(media_type=RequestEncodingType.MULTI_PART)],
) -> str:
    """
    Upload a file to infer sign language from.
    author: Johanna Schwarz
    """
    content = await data.read()
    print(data)
    return f"received {data.filename}"


app = Litestar(
    route_handlers=[handle_file_upload],
    openapi_config=OpenAPIConfig(
        title="Sign Language Detection API",
        version="0.1.0",
        render_plugins=[ScalarRenderPlugin()],
    ),
    cors_config=CORSConfig(),
)
