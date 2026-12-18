from PIL import Image, ImageOps


def create_canvas(image, left=0, top=0, right=0, bottom=0, fill=(128, 128, 128)):
    image = ImageOps.exif_transpose(image).convert("RGB")

    w, h = image.size

    if min(left, top, right, bottom) < 0:
        raise ValueError("Padding must be non-negative.")

    width = left + w + right
    height = top + h + bottom
    canvas = Image.new("RGB", (width, height), fill)
    canvas.paste(image, (left, top))
    bbox = (left, top, left + w, top + h)

    # 255 denotes the extension, 0 the retained image.
    mask = Image.new("L", (width, height), 255)
    mask.paste(0, bbox)

    return canvas, mask, bbox


def make_pair(target, bbox):
    target = target.convert("RGB")

    w, h = target.size
    x1, y1, x2, y2 = bbox
    assert 0 <= x1 < x2 <= w
    assert 0 <= y1 < y2 <= h

    canvas = Image.new("RGB", target.size, (128, 128, 128))
    canvas.paste(target.crop(bbox), (x1, y1))
    mask = Image.new("L", target.size, 255)
    mask.paste(0, bbox)

    return canvas, mask
