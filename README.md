# ScanEase — Smart Mobile Document Scanner

## Abstract
ScanEase is a responsive, local-first document scanner built with Python, OpenCV and Streamlit. It detects a paper boundary in a photograph, corrects perspective, provides practical enhancement modes, and exports scanned pages as images or one multi-page PDF.

## Problem and objectives
Phone photographs of documents often contain skew, shadows and clutter. ScanEase demonstrates a digital image processing workflow to isolate a page, flatten its perspective, improve readability and package pages for sharing. Objectives include camera/gallery input, automatic and manual cropping, enhancement controls and multi-page PDF export.

## Existing and proposed system
Manual photographs often need separate cropping and editing tools. The proposed system combines capture, computer vision correction, enhancement and export in one responsive browser interface. Processing is local; there are no paid APIs or cloud services.

## Architecture and workflow
`app.py` handles the Streamlit interface and session page collection. `image_processing.py` contains OpenCV operations. `pdf_generator.py` builds the PDF using ReportLab.

Image Capture → RGB/Gray Preprocessing → Gaussian Smoothing → Canny Edge Detection → Contours → Polygon Approximation → Four Corners → Perspective Transform → Enhancement → PNG/PDF Export.

## DIP algorithms
- RGB to grayscale: `cv2.cvtColor` reduces color channels for edge and threshold work.
- Gaussian smoothing: reduces small variations before Canny.
- Canny and contours: finds candidate document outlines.
- Polygon approximation: reduces a contour to a four-corner polygon.
- Morphological closing: joins small gaps in edges.
- Perspective transform: `getPerspectiveTransform` and `warpPerspective` map the page to a front-facing rectangle.
- Adaptive threshold: local thresholding supports uneven illumination.
- Histogram equalization / CLAHE: CLAHE locally improves contrast (Enhanced and Clean Scan modes).
- Sharpening: a convolution kernel emphasizes edges.
- Brightness and contrast: `convertScaleAbs` applies alpha and beta controls.
- Denoising: non-local means reduces noise in Clean Scan mode.

## Installation and run (Windows)
```powershell
cd ScanEase
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```
Open the local URL shown by Streamlit. To use an Android phone on the same Wi-Fi, run `streamlit run app.py --server.address 0.0.0.0`, find the computer's LAN IPv4 address with `ipconfig`, then open `http://COMPUTER_IP:8501` on the phone. Allow Python through Windows Firewall on the private network if prompted. Camera permission is handled by the mobile browser.

## Features and expected output
Use Home or Scan Document to capture/upload JPG, JPEG or PNG. A detected boundary is overlaid and perspective-corrected. The Enhancement Studio offers Original, Grayscale, Black & White, Enhanced, Sharpen and Clean Scan, with live brightness, contrast and sharpness controls. Add pages, remove pages and download a combined PDF from My Scans. Individual enhanced pages download as PNG.

## Limitations and future work
Automatic detection works best with a clear, high-contrast page occupying much of the image. Manual fallback is a rectangular crop, so it cannot manually rectify four independent corners. Streamlit's camera capture depends on browser permissions and HTTPS for some browser/device combinations. Current pages live in session memory and are cleared when the session ends. Future improvements could include draggable corner selection, page reordering, persistent projects and more robust shadow removal.

## Project structure
```text
ScanEase/
├── app.py
├── image_processing.py
├── pdf_generator.py
├── requirements.txt
├── README.md
├── assets/
└── tests/
```
