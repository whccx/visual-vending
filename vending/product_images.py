"""提供商品库原图及已登记的历史商品图片。"""

import json
import re
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi import Path as PathParam
from fastapi.responses import FileResponse

from vending.config import ROOT
from vending.protocol import PREFIX
from vending.record_videos import router as record_video_router

PRODUCT_DIR = ROOT / "tests" / "product"
LEGACY_DIR = PRODUCT_DIR / ".legacy"
SKU_ORIGINAL_PREFIX = f"{PREFIX}/media/images"
SKU_ORIGINAL_PATH = re.compile(rf"{SKU_ORIGINAL_PREFIX}/[a-f0-9]{{64}}")
router = APIRouter(prefix="/product", include_in_schema=False)
Cabinet = Annotated[str, PathParam(pattern=r"^[a-zA-Z0-9_-]{1,128}$")]
Product = Annotated[str, PathParam(pattern=r"^[0-9]{1,18}$")]
Original = Annotated[str, PathParam(pattern=r"^image_[0-9]+(_white)?\.png$")]
Legacy = Annotated[str, PathParam(pattern=r"^product_[0-9]+_[a-zA-Z0-9]+\.png$")]


def catalog_urls() -> dict[str, str]:
    """读取经原始文件校验的旧 URL 与当前商品图库的对应关系。"""
    try:
        return json.loads((LEGACY_DIR / "urls.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def png_file(path: Path, root: Path) -> FileResponse:
    if path.resolve() != path or not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(404, "商品图片不存在")
    return FileResponse(path, media_type="image/png", headers={"X-Content-Type-Options": "nosniff"})


@router.api_route("/{cabinet}/{product}/{filename}", methods=["GET", "HEAD"])
def original(cabinet: Cabinet, product: Product, filename: Original) -> FileResponse:
    return png_file(PRODUCT_DIR / cabinet / product / filename, PRODUCT_DIR)


@router.api_route("/{product}/{filename}", methods=["GET", "HEAD"])
def legacy_original(product: Product, filename: Legacy) -> FileResponse:
    return png_file(LEGACY_DIR / product / filename, LEGACY_DIR)


# 本地 HTTP 入口只挂载只读媒体路由。
media_app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
media_app.include_router(router)
media_app.include_router(record_video_router)
