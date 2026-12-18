import cv2
import lpips
import numpy as np
import torch

from skimage.metrics import structural_similarity


def keep_metrics(generated, target, bbox):
    pred = np.asarray(generated.crop(tuple(bbox)), dtype=np.float32) / 255.0
    gt = np.asarray(target.crop(tuple(bbox)), dtype=np.float32) / 255.0
    mse = float(np.mean((pred - gt) ** 2))
    psnr = float(-10 * np.log10(mse)) if mse > 0 else None
    ssim = float(structural_similarity(gt, pred, channel_axis=-1, data_range=1.0))

    return {"keep_mse": mse, "keep_psnr": psnr, "keep_ssim": ssim, "exact_preservation": mse == 0}


class LPIPSEvaluator:
    def __init__(self, device="cuda"):
        self.device = device
        self.model = lpips.LPIPS(net="alex").to(device).eval()

    def tensor(self, image):
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0

        return torch.from_numpy(array).permute(2, 0, 1)[None].to(self.device)

    @torch.inference_mode()
    def score(self, pred, gt):
        if pred.size != gt.size:
            raise ValueError("LPIPS image sizes differ")

        if min(pred.size) < 64:
            scale = 64 / min(pred.size)
            size = tuple(round(v * scale) for v in pred.size)
            pred = pred.resize(size)
            gt = gt.resize(size)

        return float(self.model(self.tensor(pred), self.tensor(gt)).item())

    def extension_score(self, generated, target, bbox):
        x1, y1, x2, y2 = bbox

        w, h = target.size
        # The raw metric assigns all four corners to the left and right strips.
        regions = [(0, 0, x1, h), (x2, 0, w, h), (x1, 0, x2, y1), (x1, y2, x2, h)]
        weighted_sum = 0.0
        total_area = 0

        for region in regions:
            a, b, c, d = region
            area = (c - a) * (d - b)

            if area <= 0:
                continue
            score = self.score(generated.crop(region), target.crop(region))

            weighted_sum += area * score

            total_area += area

        if total_area == 0:
            return None

        return weighted_sum / total_area


def displacement_metrics(generated, target, bbox):
    pred = np.asarray(generated.crop(tuple(bbox)).convert("L"))
    gt = np.asarray(target.crop(tuple(bbox)).convert("L"))
    sift = cv2.SIFT_create()

    kp1, des1 = sift.detectAndCompute(gt, None)

    kp2, des2 = sift.detectAndCompute(pred, None)
    failure = {
        "matching_success": False,
        "displacement_px": None,
        "scale_error": None,
        "inlier_count": 0,
    }

    if des1 is None or des2 is None:
        return failure

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(des1, des2, k=2)
    good = []

    for pair in pairs:
        if len(pair) != 2:
            continue

        m, n = pair

        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 8:
        return failure

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good])
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good])

    matrix, inliers = (
        cv2.estimateAffinePartial2D(
            src_pts,
            dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
        )
    )

    if matrix is None or inliers is None:
        return failure

    inlier_count = int(inliers.sum())

    if inlier_count < 8:
        return failure

    if inlier_count / len(good) < 0.5:
        return failure

    h, w = gt.shape
    corners = np.float32([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
    transformed = corners @ matrix[:, :2].T + matrix[:, 2]
    error = np.linalg.norm(transformed - corners, axis=1).mean()
    scale = np.sqrt(matrix[0, 0] ** 2 + matrix[1, 0] ** 2)

    return {
        "matching_success": True,
        "displacement_px": float(error),
        "scale_error": float(abs(scale - 1.0)),
        "inlier_count": inlier_count,
    }


def seam_error(generated, target, mask):
    pred = np.asarray(generated, dtype=np.float32) / 255.0
    gt = np.asarray(target, dtype=np.float32) / 255.0
    mask = np.asarray(mask.convert("L")) == 255
    edge_x = mask[:, 1:] != mask[:, :-1]
    edge_y = mask[1:] != mask[:-1]
    error_x = np.abs((pred[:, 1:] - pred[:, :-1]) - (gt[:, 1:] - gt[:, :-1]))[edge_x]
    error_y = np.abs((pred[1:] - pred[:-1]) - (gt[1:] - gt[:-1]))[edge_y]
    values = np.concatenate([error_x.reshape(-1), error_y.reshape(-1)])

    if values.size == 0:
        return None

    return float(values.mean())


def evaluate_image(generated, target, mask, bbox, perceptual):
    generated = generated.convert("RGB")
    target = target.convert("RGB")

    if not (generated.size == target.size == mask.size):
        raise ValueError("Image size mismatch")

    result = keep_metrics(generated, target, bbox)

    result.update(displacement_metrics(generated, target, bbox))
    result["keep_lpips"] = perceptual.score(generated.crop(tuple(bbox)), target.crop(tuple(bbox)))
    result["extend_lpips"] = perceptual.extension_score(generated, target, bbox)
    result["seam_error"] = seam_error(generated, target, mask)

    return result
