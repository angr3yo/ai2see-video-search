"""Save the text vectors for a list of phrases next to a copy of the index vectors.

    python experiments/dump_vectors.py --index index --out stage4_vectors.npz

Lets ranking and ordering rules be developed without loading a model.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vsearch.index import load  # noqa: E402
from vsearch.model import Encoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--index", default="index")
ap.add_argument("--phrases", default=str(ROOT / "eval/stage4_phrases.json"))
ap.add_argument("--out", default="stage4_vectors.npz")
ap.add_argument("--device", default="auto")
a = ap.parse_args()
meta, ix = load(a.index)
enc = Encoder(meta["model"], meta["weights"], a.device)
phrases = json.loads(Path(a.phrases).read_text())
text = np.stack([enc.text(p) for p in phrases])
np.savez(a.out, vectors=ix["vectors"].astype(np.float16), crop_id=ix["crop_id"], video=ix["video"],
         time_s=ix["time_s"], text=text, phrases=json.dumps(phrases), videos=json.dumps(ix["videos"]))
print(f"wrote {a.out}: {len(phrases)} phrases, {Path(a.out).stat().st_size / 1e6:.1f} MB")
