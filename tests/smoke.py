"""End-to-end check with generated pixels. No model, network or user footage."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

import cv2 as cv
import numpy as np


def test():
    here = Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix="replacement test ") as tmp:
        base = Path(tmp)
        src, out = base / "input.mp4", base / "take"
        fg, bg = base / "layers", base / "plate"
        fg.mkdir()
        bg.mkdir()
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "color=red:s=128x96:r=25:d=0.24", "-vf", "select=not(eq(n\\,3))",
                        "-fps_mode", "passthrough", "-c:v", "libx264", str(src)], check=True)
        for i in range(5):
            name = f"{i:06d}.png"
            layer = np.zeros((96, 128, 4), np.uint8)
            layer[8:70, 8:70] = (255, 0, 0, 128)
            assert cv.imwrite(str(fg / name), layer)
            assert cv.imwrite(str(bg / name), np.full((96, 128, 3), (0, 255, 0), np.uint8))
        cmd = [sys.executable, str(here / "scripts" / "replace.py"), str(src), str(fg),
               "--background", str(bg), "--out", str(out)]
        subprocess.run([*cmd, "--protect", "0", "0", "20", "20"], check=True)
        for i in range(5):
            name = f"{i:06d}.png"
            a = cv.imread(str(out / "source" / name))
            b = cv.imread(str(out / "frames" / name))
            assert np.array_equal(a[:20, :20], b[:20, :20])
            assert b[40, 40].tolist() == [128, 127, 0]
            assert b[90, 90].tolist() == [0, 255, 0]
        assert (out / "compare.mp4").stat().st_size > 0
        subprocess.run([*cmd, "--resume"], check=True)


if __name__ == "__main__":
    test()
