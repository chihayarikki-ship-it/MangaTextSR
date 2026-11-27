"""无损缩小：当前 JPEG 像素不变、只采用更小编码、多格式容器校验。"""
from pathlib import Path
import io,sys,tempfile,unittest
from unittest import mock
import numpy as np
from PIL import Image,ImageChops
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app import cache,config,kfxio,worker
from app.control import JobCancelled
from tests.test_kfxio import SAMPLE,HAS_SAMPLE
from tests.test_pipeline_flow import Harness,FakeBook

class EncodingTest(unittest.TestCase):
    def image(self,mode='L'):
        shape=(181,151) if mode=='L' else (181,151,3)
        return Image.fromarray(np.random.default_rng(17).integers(0,256,shape,dtype=np.uint8))
    def test_jpeg_default_is_byte_for_byte_unchanged(self):
        image=self.image();expected=kfxio._encode_jpeg(image)
        result=kfxio._encode_page(image,encoding='jpeg')
        self.assertEqual(result['data'],expected);self.assertEqual(result['format'],'jpeg')
    def test_noisy_color_jpeg_retry_matches_large_buffer_public_encoder(self):
        from PIL import ImageFile
        image=self.image('RGB');saved=ImageFile.MAXBLOCK
        with mock.patch.object(ImageFile,'MAXBLOCK',image.width*image.height*8+65536):
            expected=io.BytesIO();image.save(expected,format='JPEG',quality=config.JPEG_QUALITY,
                subsampling=config.JPEG_SUBSAMPLING,progressive=config.JPEG_PROGRESSIVE,optimize=config.JPEG_OPTIMIZE)
        self.assertEqual(kfxio._encode_jpeg(image),expected.getvalue())
        self.assertEqual(ImageFile.MAXBLOCK,saved)
    def test_png_preserves_current_jpeg_pixels_for_gray_and_color(self):
        for mode in ('L','RGB'):
            with self.subTest(mode=mode):
                image=self.image(mode)
                if mode=='RGB':
                    image=Image.new('RGB',(151,181),'white')
                    image.paste((20,30,200),(10,10,40,150))
                    for y in range(20,170,10):image.paste((20,20,20),(50,y,140,y+3))
                baseline=kfxio._encode_jpeg(image)
                result=kfxio._encode_page(image,encoding='lossless-small')
                self.assertEqual(result['format'],'png');self.assertLess(len(result['data']),len(baseline))
                with Image.open(io.BytesIO(baseline)) as before,Image.open(io.BytesIO(result['data'])) as after:
                    self.assertIsNone(ImageChops.difference(before.convert('RGB'),after.convert('RGB')).getbbox())
                    self.assertEqual(kfxio._pixel_sha256(after),result['pixels_sha256'])
    def test_larger_png_falls_back_to_identical_jpeg(self):
        image=Image.new('RGB',(200,200),(50,90,130));baseline=kfxio._encode_jpeg(image)
        buf=io.BytesIO();image.save(buf,format='PNG',compress_level=0)
        self.assertGreater(len(buf.getvalue()),len(baseline))
        with mock.patch.object(kfxio,'_encode_png',return_value=buf.getvalue()):
            result=kfxio._encode_page(image,encoding='lossless-small')
        self.assertEqual(result['format'],'jpeg');self.assertEqual(result['data'],baseline)
    def test_cancel_after_png_encode_stops_before_returning(self):
        stopped=[False]
        def check():
            if stopped[0]:raise JobCancelled('stop')
        def encode(image):
            stopped[0]=True;return b'png'
        with mock.patch.object(kfxio,'_encode_png',side_effect=encode):
            with self.assertRaises(JobCancelled):kfxio._encode_page(self.image(),encoding='lossless-small',cancel_check=check)
    def test_unknown_encoding_rejected(self):
        with self.assertRaises(kfxio.KfxError):kfxio._encode_page(self.image(),encoding='webp')
    def test_profile_tracks_mode_without_invalidating_enhancement_cache(self):
        before=cache.recipe_digest(cache.recipe(config.DEFAULT_ENHANCE))
        profile=cache.encode_profile('lossless-small')
        self.assertEqual(profile['mode'],'lossless-small')
        self.assertEqual(before,cache.recipe_digest(cache.recipe(config.DEFAULT_ENHANCE)))
    def test_worker_forwards_mode_and_keeps_legacy_default(self):
        for mode in ('jpeg','lossless-small'):
            spec=worker.build_spec(worker.parse_args(['--input','sample.kfx','--encoding',mode]))
            self.assertEqual(spec['encoding'],mode)
        self.assertEqual(worker.build_spec(worker.parse_args(['--input','sample.kfx']))['encoding'],'jpeg')

@unittest.skipUnless(HAS_SAMPLE,'没有样书')
class ContainerTest(unittest.TestCase):
    def build(self,folder,mutate=None):
        book=kfxio.KfxBook(SAMPLE)
        try:
            book.open();nav=book.navigation_snapshot();ref=book.pages()[0]
            image=EncodingTest().image()
            written=book.set_page_image(ref,image,encoding='lossless-small')
            self.assertEqual(written['format'],'png')
            if mutate:mutate(book,ref,written)
            target=folder/'candidate.kfx';book.write_single_kfx(target)
            expected={'pages':[page.name for page in book.pages()],'images':{ref.name:written},'thumbs':{},'asin':book.identity.get('asin','')}
        finally:book.close()
        return target,expected,nav
    def verify(self,built):return kfxio.verify(*built,cache.file_sha256(SAMPLE),SAMPLE)
    def test_png_container_roundtrip_checks_format_and_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            built=self.build(Path(folder));checks=self.verify(built)
            self.assertEqual(checks['images_checked'],1);self.assertEqual(checks['page_pixels_checked'],1)
            book=kfxio.KfxBook(built[0]);book.open(regenerate_identity=False)
            try:self.assertEqual(book.pages()[0].symbol,'$284')
            finally:book.close()
    def test_wrong_pixel_fingerprint_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            built=self.build(Path(folder));built[1]['images'][next(iter(built[1]['images']))]['pixels_sha256']='0'*64
            with self.assertRaises(kfxio.ValidationError):self.verify(built)
    def test_png_labeled_as_jpeg_is_rejected(self):
        def mutate(book,ref,written):
            IS=kfxio._kfx()[3];desc=book._resource_desc[ref.name]
            desc.value[IS('$161')]=IS('$285');desc.value[IS('$162')]='image/jpg'
            written['format']='jpeg'
        with tempfile.TemporaryDirectory() as folder:
            built=self.build(Path(folder),mutate)
            with self.assertRaises(kfxio.ValidationError):self.verify(built)
    def test_wrong_png_mime_is_rejected(self):
        def mutate(book,ref,written):book._resource_desc[ref.name].value[kfxio._kfx()[3]('$162')]='image/jpg'
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(kfxio.ValidationError):self.verify(self.build(Path(folder),mutate))

class PipelineEncodingTest(Harness):
    def test_mode_flows_through_spec_and_record(self):
        original=FakeBook.set_page_image;seen=[]
        def write(book,ref,image,encoding='jpeg',mono=None):
            seen.append(encoding);result=original(book,ref,image,encoding,mono)
            result.update(format='png',reference_jpeg_bytes=result['bytes']+10,bytes_saved=10)
            return result
        with mock.patch.object(FakeBook,'set_page_image',new=write):
            result=self.run_job(spec={'encoding':'lossless-small'})
        self.assertEqual(seen,['lossless-small']*3)
        self.assertEqual(result['image_formats'],{'png':3});self.assertEqual(result['encoding_bytes_saved'],30)
        record=cache.read_json(self.record_path())
        self.assertEqual(record['encode']['mode'],'lossless-small')
        self.assertEqual(record['records'][0]['image_format'],'png')
    def test_unknown_mode_is_rejected_before_writing(self):
        with self.assertRaises(pipeline.JobFailed):self.run_job(encoding='webp')
        self.assertFalse(self.output_path().exists())

from app import pipeline
if __name__=='__main__':unittest.main()
