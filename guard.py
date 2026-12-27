"""Guard Hunyuan3D-2mv-Turbo wave runs against accidental huge floods."""
import os
import struct
import sys
from pathlib import Path

MAX_QUEUE = int(os.environ.get("MAX_QUEUE", "120"))
MAX_PER_WAVE = int(os.environ.get("MAX_PER_WAVE", "24"))
EXTS = {".png", ".jpg", ".jpeg", ".webp"}
force = os.environ.get("FORCE_REBUILD", "false").lower() == "true"


def is_valid_glb(p: Path) -> bool:
    if not p.is_file():
        return False
    sz = p.stat().st_size
    if sz < 20:
        return False
    with p.open("rb") as f:
        hdr = f.read(12)
    if len(hdr) != 12:
        return False
    magic, ver, decl = struct.unpack("<4sII", hdr)
    return magic == b"glTF" and ver == 2 and decl == sz


input_dir = Path("input")
pending = [
    p.name for p in sorted(input_dir.iterdir())
    if p.is_file()
    and p.suffix.lower() in EXTS
    and (force or not is_valid_glb(Path("download", f"{p.stem}_hunyuan.glb")))
] if input_dir.exists() else []

if len(pending) > MAX_QUEUE:
    msg = (
        f"BLOCKED: {len(pending)} pending images exceed queue safety cap ({MAX_QUEUE}). "
        "Move extra images out of input/ or raise MAX_QUEUE."
    )
    print(f"::error title=Queue limit::{msg}")
    sys.exit(1)

print(f"Guard OK: {len(pending)} pending model(s) in input/ (queue cap {MAX_QUEUE}, wave cap {MAX_PER_WAVE}).")
