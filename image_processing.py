"""Local OpenCV pipeline for ScanEase."""
import cv2
import numpy as np


def order_points(points):
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def detect_document(image):
    h, w = image.shape[:2]
    scale = min(1.0, 1200 / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image.copy()
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:20]:
        if cv2.contourArea(c) < small.shape[0] * small.shape[1] * .08: continue
        p = cv2.approxPolyDP(c, .02 * cv2.arcLength(c, True), True)
        if len(p) == 4 and cv2.isContourConvex(p):
            return order_points(p.reshape(4, 2) / scale)
    return None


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
