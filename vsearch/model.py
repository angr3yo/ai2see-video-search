"""Image and text encoders (OpenCLIP) and the preprocessing for frames and queries."""
import re

import cv2
import numpy as np
import torch

DEFAULT_MODEL = "ViT-B-16-SigLIP2"
DEFAULT_WEIGHTS = "webli"
FITS = ("squash", "letterbox", "centercrop")

TEMPLATES = (
    "{}",
    "a photo of {}",
    "a video frame showing {}",
    "a security camera view of {}",
)
# "Find ..." / "Show ..." is an instruction to the system, not something visible.
_COMMAND = re.compile(
    r"^\s*(?:please\s+)?(?:find|show|locate|retrieve|get|return|search for|look for)"
    r"(?:\s+me)?\s+", re.I)


def clean_query(text):
    out = _COMMAND.sub("", text).strip().rstrip(".?!").strip()
    return out or text.strip()


def pick_device(name="auto"):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def fit_frame(bgr, size, fit):
    """BGR frame -> size x size RGB uint8.

    squash keeps the whole frame and all pixels (aspect ratio changes),
    letterbox keeps the whole frame and aspect ratio (objects get smaller),
    centercrop is CLIP's default (drops the sides of a wide frame).
    """
    h, w = bgr.shape[:2]
    if fit == "centercrop":
        s = min(h, w)
        y, x = (h - s) // 2, (w - s) // 2
        bgr = bgr[y:y + s, x:x + s]
    elif fit == "letterbox":
        s = max(h, w)
        top, left = (s - h) // 2, (s - w) // 2
        bgr = cv2.copyMakeBorder(bgr, top, s - h - top, left, s - w - left,
                                 cv2.BORDER_CONSTANT, value=(104, 116, 122))
    elif fit != "squash":
        raise ValueError(f"unknown fit: {fit}")
    interp = cv2.INTER_AREA if bgr.shape[0] > size else cv2.INTER_CUBIC
    return cv2.cvtColor(cv2.resize(bgr, (size, size), interpolation=interp), cv2.COLOR_BGR2RGB)


class Encoder:
    def __init__(self, model=DEFAULT_MODEL, weights=DEFAULT_WEIGHTS, device="auto"):
        import open_clip
        self.name, self.weights, self.device = model, weights, pick_device(device)
        torch.manual_seed(0)
        # weights="random" exists only so the tests can run without a download.
        net = open_clip.create_model(model, pretrained=None if weights == "random" else weights)
        self.net = net.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(model)
        size = net.visual.image_size
        self.size = size[0] if isinstance(size, (tuple, list)) else size
        self.mean = torch.tensor(net.visual.image_mean).view(1, 3, 1, 1)
        self.std = torch.tensor(net.visual.image_std).view(1, 3, 1, 1)

    @torch.inference_mode()
    def images(self, batch):
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float() / 255.0
        x = ((x - self.mean) / self.std).to(self.device)
        z = self.net.encode_image(x).float()
        return torch.nn.functional.normalize(z, dim=-1).cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def text(self, query, clean=True, templates=TEMPLATES):
        """One unit vector per query: the mean of its prompt-template embeddings."""
        q = clean_query(query) if clean else query
        tokens = self.tokenizer([t.format(q) for t in templates]).to(self.device)
        z = torch.nn.functional.normalize(self.net.encode_text(tokens).float(), dim=-1).mean(0)
        return torch.nn.functional.normalize(z, dim=0).cpu().numpy().astype(np.float32)
