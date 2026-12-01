"""Local OpenCV pipeline for ScanEase."""
import cv2
import numpy as np


def order_points(points):
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def detect_document(image):
    """Find the most plausible page quadrilateral across several edge/threshold views."""
    h, w = image.shape[:2]
    if image is None or image.size == 0 or image.ndim not in (2, 3):
        return None
    scale = min(1.0, 1200 / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image.copy()
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if small.ndim == 3 else small
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    area_image = float(gray.shape[0] * gray.shape[1])
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    # Independent representations address color paper, fabric texture, shadows and glare.
    smooth = [cv2.GaussianBlur(gray, (5, 5), 0),
              cv2.bilateralFilter(gray, 9, 65, 65)]
    views = []
    for base in smooth:
        views.extend([cv2.Canny(base, 35, 110), cv2.Canny(base, 60, 180),
                      cv2.Canny(base, 90, 240)])
        adaptive = cv2.adaptiveThreshold(base, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 31, 7)
        views.extend([adaptive, cv2.bitwise_not(adaptive)])
    otsu = cv2.threshold(smooth[0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    views.extend([otsu, cv2.bitwise_not(otsu)])

    candidates = []
    for view in views:
        closed = cv2.morphologyEx(view, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:18]:
            area = cv2.contourArea(contour)
            if area < area_image * .12 or area > area_image * .98:
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0: continue
            for epsilon in (.012, .018, .025, .035):
                poly = cv2.approxPolyDP(contour, epsilon * perimeter, True)
                if len(poly) != 4 or not cv2.isContourConvex(poly): continue
                pts = order_points(poly.reshape(4, 2))
                score = _quadrilateral_score(pts, area, area_image)
                if score > .42:
                    candidates.append((score, pts))
                break
    if not candidates:
        return None
    # Prefer larger, clean, page-like quads; suppress nested text boxes and inner objects.
    candidates.sort(key=lambda item: item[0], reverse=True)
    best_score, best = candidates[0]
    for score, pts in candidates[1:]:
        if score < best_score * .92: break
        if _same_region(pts, best, small.shape[1], small.shape[0]):
            continue
        # An almost equally strong, substantially different crop is ambiguous.
        return None
    return best / scale


def _quadrilateral_score(points, contour_area, image_area):
    """Score area, rectangular corner geometry, convexity and plausible page ratio."""
    pts = order_points(points)
    edges = np.array([np.linalg.norm(pts[(i + 1) % 4] - pts[i]) for i in range(4)])
    if np.min(edges) < 12: return 0.0
    area = abs(cv2.contourArea(pts.astype(np.float32)))
    if area <= 0: return 0.0
    # Four corners should be near right angles, while allowing camera perspective.
    cosines = []
    for i in range(4):
        a = pts[(i - 1) % 4] - pts[i]
        b = pts[(i + 1) % 4] - pts[i]
        cosines.append(abs(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))))
    geometry = float(np.mean([max(0.0, 1.0 - c / .72) for c in cosines]))
    ratio = max((edges[0] + edges[2]) / max(edges[1] + edges[3], 1),
                (edges[1] + edges[3]) / max(edges[0] + edges[2], 1))
    ratio_score = max(0.0, 1.0 - max(0.0, ratio - 1.5) / 2.8)
    coverage = area / image_area
    area_score = min(1.0, coverage / .48)
    solidity = min(1.0, area / max(float(contour_area), 1.0))
    return .42 * area_score + .28 * geometry + .18 * ratio_score + .12 * solidity


def _same_region(a, b, width, height):
    ca, cb = np.mean(a, axis=0), np.mean(b, axis=0)
    return np.linalg.norm((ca - cb) / np.array([width, height])) < .055


def perspective_correct(image, corners):
    tl, tr, br, bl = order_points(corners)
    width = int(max(np.linalg.norm(br-bl), np.linalg.norm(tr-tl)))
    height = int(max(np.linalg.norm(tr-br), np.linalg.norm(tl-bl)))
    if min(width, height) < 2: raise ValueError('Invalid crop dimensions')
    dest = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], np.float32)
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(np.array([tl,tr,br,bl],np.float32), dest), (width,height))


def enhance(image, mode):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    if mode == 'Original': return image.copy()
    if mode == 'Grayscale': return gray
    if mode == 'Black & White': return cv2.adaptiveThreshold(cv2.GaussianBlur(gray,(5,5),0),255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,11)
    if mode == 'Enhanced': return cv2.cvtColor(cv2.createCLAHE(2.0,(8,8)).apply(gray), cv2.COLOR_GRAY2RGB)
    if mode == 'Sharpen':
        return cv2.filter2D(image,-1,np.array([[0,-1,0],[-1,5,-1],[0,-1,0]]))
    if mode == 'Clean Scan':
        den=cv2.fastNlMeansDenoising(gray,None,10,7,21)
        contrast=cv2.createCLAHE(2.5,(8,8)).apply(den)
        return cv2.adaptiveThreshold(contrast,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,9)
    raise ValueError('Unknown enhancement mode')


def adjust_image(image, brightness=0, contrast=1.0, sharpness=0):
    out=cv2.convertScaleAbs(image, alpha=float(contrast), beta=int(brightness))
    if sharpness:
        blur=cv2.GaussianBlur(out,(0,0),2)
        out=cv2.addWeighted(out,1+float(sharpness),blur,-float(sharpness),0)
    return out
