from io import BytesIO
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from PIL import Image

def create_pdf(images):
    if not images: raise ValueError('Add at least one scanned page.')
    out=BytesIO(); pdf=canvas.Canvas(out)
    for array in images:
        img=Image.fromarray(array).convert('RGB')
        w,h=img.size; pdf.setPageSize((w,h)); pdf.drawImage(ImageReader(img),0,0,width=w,height=h,preserveAspectRatio=True); pdf.showPage()
    pdf.save(); out.seek(0); return out.getvalue()
