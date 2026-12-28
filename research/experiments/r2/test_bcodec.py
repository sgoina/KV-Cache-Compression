"""The checks of test_acodec.py applied to the submission variant bcodec.py (logits check through the shared layer code of acodec)."""
import os, runpy, sys, types
from pathlib import Path
import acodec, bcodec as vcodec
vcodec.KVCompressor._score = acodec.KVCompressor._score; init = vcodec.KVCompressor.__init__


def patched(self, *a, **k): init(self, *a, **k); self.cfg.setdefault("own_share", 0.1); self.cfg.setdefault("own_gain", 0.5); self.cfg["share"] = float(os.environ.get("SHARE", self.cfg["share"]))          # assets without ranking (share 0) need SHARE=0.3 here; test_ship.py covers them as shipped


vcodec.KVCompressor.__init__ = patched; sys.modules["acodec"] = vcodec; runpy.run_path(str(Path(__file__).with_name("test_acodec.py")), run_name="__main__")
