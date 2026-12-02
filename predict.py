"""Score one or more photos with the trained model.

Usage (from the repo root):
    python -m ml.predict photo1.jpg photo2.jpg
Writes <name>_result.png next to each photo, with a box on the highest-scoring region.

Output is 'lesion-like appearance', NOT a diagnosis. A low score is not reassurance.
"""
import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from ml.common import eval_transform, load_checkpoint

TILE = 224      # same scale as the 224x224 training patches
STRIDE = 112


def tile_boxes(w, h, tile=TILE, stride=STRIDE):
    t = min(tile, w, h)
    xs = list(range(0, max(w - t, 0) + 1, stride))
    ys = list(range(0, max(h - t, 0) + 1, stride))
    if xs[-1] != w - t:
        xs.append(w - t)
    if ys[-1] != h - t:
        ys.append(h - t)
    return [(x, y, x + t, y + t) for y in ys for x in xs]


@torch.no_grad()
def probs(model, tf, images):
    batch = torch.stack([tf(im) for im in images])
    return torch.sigmoid(model(batch).squeeze(1)).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--ckpt", default="models/foot_cls.pt")
    a = ap.parse_args()

    model, ck = load_checkpoint(a.ckpt)
    tf, thr = eval_transform(ck["size"]), ck["threshold"]

    for path in a.images:
        img = Image.open(path).convert("RGB")
        whole = probs(model, tf, [img])[0]
        boxes = tile_boxes(*img.size)
        tp = probs(model, tf, [img.crop(b) for b in boxes])
        best = max(range(len(tp)), key=tp.__getitem__)
        top3 = sorted(tp, reverse=True)[:3]
        flagged = max(whole, tp[best]) >= thr

        out = img.copy()
        d = ImageDraw.Draw(out)
        d.rectangle(boxes[best], outline=(255, 0, 0) if flagged else (0, 200, 0),
                    width=max(3, img.size[0] // 150))
        out_path = str(Path(path).with_name(Path(path).stem + "_result.png"))
        out.save(out_path)

        print(f"\n{path}")
        print(f"  whole-image score : {whole:.3f}")
        print(f"  best tile score   : {tp[best]:.3f}  (mean of top 3: {sum(top3)/len(top3):.3f}, "
              f"{len(boxes)} tiles)")
        print(f"  threshold         : {thr:.3f}")
        print("  -> " + ("LESION-LIKE APPEARANCE: show this to a doctor." if flagged else
                         "Nothing flagged. This is NOT reassurance; check the feet yourself/with a doctor."))
        print(f"  annotated image   : {out_path}")


if __name__ == "__main__":
    main()
