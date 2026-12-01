import unittest
import numpy as np
from image_processing import detect_document, perspective_correct, enhance, adjust_image
from pdf_generator import create_pdf

class ProcessingTests(unittest.TestCase):
    def setUp(self):
        self.image=np.full((300,220,3),245,np.uint8)
        self.image[25:275,20:200]=[40,70,100]

    def test_detect_and_warp(self):
        corners=detect_document(self.image)
        self.assertIsNotNone(corners)
        result=perspective_correct(self.image,corners)
        self.assertGreater(result.shape[0],0)

    def test_modes_and_adjustment(self):
        for mode in ['Original','Grayscale','Black & White','Enhanced','Sharpen','Clean Scan']:
            self.assertGreater(enhance(self.image,mode).size,0)
        self.assertGreater(adjust_image(self.image,10,1.2,.3).size,0)

    def test_pdf_and_empty(self):
        data=create_pdf([self.image,np.zeros((100,200),np.uint8)])
        self.assertTrue(data.startswith(b'%PDF'))
        with self.assertRaises(ValueError): create_pdf([])

if __name__=='__main__': unittest.main()
