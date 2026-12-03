"""识别记录中已发布的视频。文件名使用原文件的 SHA-256。"""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path
from fastapi.responses import FileResponse

from vending.config import ROOT

router = APIRouter(prefix="/videos", include_in_schema=False)


@router.api_route("/{digest}.mp4", methods=["GET", "HEAD"])
def recording(digest: Annotated[str, Path(pattern=r"^[a-f0-9]{64}$")]) -> FileResponse:
    path = ROOT / "data" / "record-videos" / f"{digest}.mp4"
    if path.is_symlink() or not path.is_file():
        raise HTTPException(404, "录像不存在")
    return FileResponse(path, media_type="video/mp4")
