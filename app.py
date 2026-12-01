import streamlit as st
import numpy as np, cv2
from PIL import Image
from io import BytesIO
from image_processing import detect_document, perspective_correct, enhance, adjust_image
from pdf_generator import create_pdf

st.set_page_config(page_title='ScanEase',page_icon='▣',layout='wide')
st.markdown('''<style>
.stApp{background:#f4f6fb;color:#17233f}.block-container{max-width:1100px;padding-top:1.2rem}
[data-testid="stSidebar"]{background:#101b36;color:white} .stButton>button,.stDownloadButton>button{border-radius:12px;min-height:46px;font-weight:650}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:18px!important}
@media(max-width:700px){.block-container{padding:1rem .8rem}.stImage img{max-height:65vh;object-fit:contain}}
</style>''',unsafe_allow_html=True)
if 'pages' not in st.session_state: st.session_state.pages=[]
if 'current' not in st.session_state: st.session_state.current=None
st.sidebar.markdown('## ▣ ScanEase\n*Your documents. Digitized beautifully.*')
page=st.sidebar.radio('Navigate',['Home','Scan Document','Enhancement Studio','My Scans','About Project'])
st.title('ScanEase')
st.caption('Your documents. Digitized beautifully.')

def load_image(file):
    try:
        file.seek(0)
        raw=np.asarray(Image.open(file).convert('RGB'))
        if raw.size>50_000_000: raise ValueError('Image is too large (limit: about 50 megapixels).')
        return raw
    except Exception as e: st.error(f'Could not read image: {e}'); return None

def source_input():
    a,b=st.columns(2)
    with a: cam=st.camera_input('Capture with camera')
    with b: upload=st.file_uploader('Choose from gallery',type=['jpg','jpeg','png'])
    f=cam or upload
    return load_image(f) if f else None

if page in ('Home','Scan Document'):
    st.markdown('### Turn a photo into a clean, shareable scan')
    st.write('Capture a page or choose an image. ScanEase finds its edges, corrects perspective and prepares it for export.')
    img=source_input()
    if img is not None:
        st.image(img,caption='Original photograph',use_container_width=True)
        corners=detect_document(img)
        if corners is None:
            st.warning('No clear document boundary found. Select four corners manually to crop the page.')
            st.caption('Adjust each corner using the touch-friendly controls. Coordinates are relative to the image shown above.')
            h,w=img.shape[:2]
            defaults=[(0,0),(w-1,0),(w-1,h-1),(0,h-1)]
            points=[]
            for idx,(name,(dx,dy)) in enumerate(zip(['Top-left','Top-right','Bottom-right','Bottom-left'],defaults)):
                st.markdown(f'**{name}**')
                c1,c2=st.columns(2)
                x=c1.slider('Horizontal',0,w-1,dx,key=f'manual_x_{idx}')
                y=c2.slider('Vertical',0,h-1,dy,key=f'manual_y_{idx}')
                points.append((x,y))
            manual=np.asarray(points,dtype=np.float32)
            preview=img.copy()
            cv2.polylines(preview,[manual.astype(np.int32)],True,(30,180,110),max(3,img.shape[1]//400))
            for idx,(x,y) in enumerate(manual): cv2.circle(preview,(int(x),int(y)),max(8,img.shape[1]//70),(30,180,110),-1)
            st.image(preview,caption='Manual crop preview',use_container_width=True)
            if st.button('Apply four-corner crop',use_container_width=True):
                try: st.session_state.current=perspective_correct(img,manual)
                except Exception as e: st.error(f'Could not apply crop: {e}')
        else:
            overlay=img.copy(); cv2.polylines(overlay,[corners.astype(np.int32)],True,(30,180,110),max(3,img.shape[1]//400))
            st.image(overlay,caption='Detected document boundary',use_container_width=True)
            try:
                corrected=perspective_correct(img,corners); st.session_state.current=corrected
                st.success('Document detected and perspective corrected.')
            except Exception as e: st.error(f'Correction failed: {e}')
        if st.session_state.current is not None: st.image(st.session_state.current,caption='Perspective corrected',use_container_width=True)
elif page=='Enhancement Studio':
    if st.session_state.current is None: st.info('Scan or upload a page first.'); st.stop()
    mode=st.selectbox('Processing mode',['Original','Grayscale','Black & White','Enhanced','Sharpen','Clean Scan'])
    b=st.slider('Brightness',-100,100,0); c=st.slider('Contrast',.5,2.0,1.0,.05); s=st.slider('Sharpness',0.,2.,0.,.1)
    result=adjust_image(enhance(st.session_state.current,mode),b,c,s)
    st.image(result,caption=f'{mode} preview',use_container_width=True)
    st.download_button('Download page as PNG',cv2.imencode('.png',cv2.cvtColor(result,cv2.COLOR_RGB2BGR) if result.ndim==3 else result)[1].tobytes(),'ScanEase_Page.png','image/png')
    if st.button('Add page to My Scans'): st.session_state.pages.append(result.copy()); st.success(f'Added. {len(st.session_state.pages)} page(s) saved.')
elif page=='My Scans':
    st.subheader(f'My Scans · {len(st.session_state.pages)} page(s)')
    for i,p in enumerate(st.session_state.pages):
        st.image(p,caption=f'Page {i+1}',width=300)
        if st.button(f'Remove page {i+1}',key=f'rm{i}'): st.session_state.pages.pop(i); st.rerun()
    if st.session_state.pages:
        try: st.download_button('Download combined PDF',create_pdf(st.session_state.pages),'ScanEase_Document.pdf','application/pdf')
        except Exception as e: st.error(f'PDF generation failed: {e}')
elif page=='About Project':
    st.subheader('A local-first document scanning project')
    st.write('ScanEase converts photographed paper documents into perspective-corrected, enhanced pages and a multi-page PDF. It demonstrates a practical digital image processing pipeline using OpenCV.')
    st.markdown('**Workflow**\n\nImage Capture → Preprocessing → Edge Detection → Contour Detection → Corner Identification → Perspective Correction → Enhancement → PDF Export')
    st.markdown('**DIP concepts:** RGB to grayscale, Gaussian smoothing, Canny edges, contour detection, polygon approximation, morphological closing, perspective transform, adaptive thresholding, histogram equalization, CLAHE, sharpening, brightness and contrast.')
    st.markdown('**Technologies:** Python, Streamlit, OpenCV, NumPy, Pillow, ReportLab. All processing runs locally.')
