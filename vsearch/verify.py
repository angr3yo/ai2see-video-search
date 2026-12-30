"""Second look: a small vision-language model says whether a frame really shows the request."""
import cv2
import numpy as np
import torch

from .model import clean_query, pick_device

DEFAULT_VERIFIER = "Qwen/Qwen3-VL-2B-Instruct"
FRAME_WIDTH, CROP_SIDE = 1280, 448  # Stage 3 view; the searcher passes its own width

CANDIDATES = 12       # moments taken from the similarity search
MIN_GAP_S = 1.0       # at least this far apart
ACCEPT = 0.8926       # midpoint between the weakest present (0.947) and the strongest absent (0.839)
                      # calibration query, see eval/calibration.json
GIVE_UP_AFTER = 3     # if none of the first three is even more likely yes than no, stop looking
GIVE_UP_BELOW = 0.5

PROMPT = (
    "The first image is a frame from a fixed camera. {}\n"
    'Description: "{}"\n'
    "Does this frame clearly show everything in the description, with the right objects, colours, "
    "place and action? If any detail is missing or different, the answer is no. Answer yes or no."
)
ONE_CROP = "The second image is a zoomed-in part of the same frame."
MORE_CROPS = "The other images are zoomed-in parts of the same frame."


def prompt(query, n_crops):
    text = PROMPT.format(ONE_CROP if n_crops == 1 else MORE_CROPS, clean_query(query))
    pictures = "<|vision_start|><|image_pad|><|vision_end|>" * (1 + n_crops)
    return f"<|im_start|>user\n{pictures}{text}<|im_end|>\n<|im_start|>assistant\n"


def views(bgr, boxes=None, width=None):
    """The whole frame, then each crop. One box or a list of boxes; the centre if there is none."""
    h, w = bgr.shape[:2]
    if not boxes:
        s = min(h, w)
        boxes = [((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)]
    elif np.isscalar(boxes[0]):
        boxes = [boxes]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    scale = min(1.0, (width or FRAME_WIDTH) / max(h, w))
    frame = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return [frame] + [cv2.resize(rgb[y0:y1, x0:x1], (CROP_SIDE, CROP_SIDE), interpolation=cv2.INTER_AREA)
                      for x0, y0, x1, y1 in boxes]


class Verifier:
    def __init__(self, name=DEFAULT_VERIFIER, device="auto", model=None, processor=None):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.name, self.device = name, pick_device(device)
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.processor = processor or AutoProcessor.from_pretrained(name)
        self.model = (model or AutoModelForImageTextToText.from_pretrained(name, dtype=dtype)).to(self.device).eval()
        tok = self.processor.tokenizer
        first = lambda words: sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})  # noqa: E731
        self.yes, self.no = first(("yes", "Yes")), first(("no", "No"))

    @torch.inference_mode()
    def probability(self, query, bgr, boxes=None, width=None):
        """P(yes) against P(no) for the first word of the answer."""
        images = views(bgr, boxes, width)
        inputs = self.processor(text=[prompt(query, len(images) - 1)], images=images,
                                return_tensors="pt").to(self.device)
        logits = self.model(**inputs, logits_to_keep=1).logits[0, -1].float()
        if not torch.isfinite(logits).all():
            raise RuntimeError("the verifier returned invalid numbers; try --device cpu")
        yes, no = torch.logsumexp(logits[self.yes], 0), torch.logsumexp(logits[self.no], 0)
        return float(torch.sigmoid(yes - no))


def decide(ask, moments, accept=ACCEPT):
    """Check moments best first. Return (found, checked), with checked sorted by P(yes).

    ask(moment) returns P(yes). Stops at the first acceptable moment, or gives up early.
    """
    checked = []
    for m in moments:
        checked.append({**m, "p_yes": round(ask(m), 4)})
        best = max(c["p_yes"] for c in checked)
        if best >= accept or (len(checked) >= GIVE_UP_AFTER and best < GIVE_UP_BELOW):
            break
    checked.sort(key=lambda m: -m["p_yes"])
    return bool(checked) and checked[0]["p_yes"] >= accept, checked
