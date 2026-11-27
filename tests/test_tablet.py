"""平板流程：任务参数、缓存/预算、多页 CBZ、原子发布与取消。"""
import io,json,sys,threading,zipfile
from pathlib import Path
from unittest import mock
import unittest
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app import config,cache,paths,pipeline,worker,imageutils,kfxio
from tests.test_pipeline_flow import Harness,FakeBook,FakeEnhancer

class ProfileTest(unittest.TestCase):
    def test_gray_detail_limit_preserves_source_across_bands(self):
        from app import tablet
        from PIL import ImageChops
        source = Image.frombytes("L", (37, 79), bytes((i * 13) % 256 for i in range(37 * 79)))
        target = (148, 316)
        with source.resize(target, Image.Resampling.LANCZOS) as reference:
            for tone in (0, 255):
                with Image.new("L", target, tone) as image:
                    tablet.limit_gray_detail(image, source, lambda: None)
                    expected = reference.point(lambda x: max(0, x - 12) if tone == 0 else min(255, x + 12))
                    self.assertIsNone(ImageChops.difference(image, expected).getbbox())

    def test_per_task_scale_and_cache_isolation(self):
        default=config.EnhanceConfig();tablet=config.EnhanceConfig(output_scale=4,fp16=False)
        self.assertEqual(default.signature()['output_scale'],2)
        self.assertEqual(tablet.signature()['output_scale'],4)
        self.assertEqual(cache.recipe(tablet)['art']['out_scale'],4)
        self.assertNotEqual(cache.recipe_digest(cache.recipe(default)),cache.recipe_digest(cache.recipe(tablet)))
        self.assertEqual(config.OUTPUT_SCALE,2)
        self.assertEqual(cache.recipe_digest(cache.recipe(tablet)),cache.recipe_digest(cache.recipe(config.EnhanceConfig(output_scale=4.0,fp16=False))))
    def test_profile_paths_are_separated_by_format(self):
        source=Path('books/A.kfx')
        self.assertEqual(paths.default_output_dir(source,'tablet-q90'),source.parent/'CBZ')
        self.assertEqual(paths.output_path_for(source,Path('out'),'tablet-q90'),Path('out/CBZ/A_平板4倍FP32_Q90.cbz'))
        self.assertEqual(paths.output_path_for(source,Path('out/CBZ'),'tablet-lossless'),Path('out/CBZ/A_平板4倍FP32_无损.cbz'))
    def test_worker_profile_reaches_pipeline(self):
        args=worker.parse_args(['--input','book.kfx','--profile','tablet-q90'])
        spec=worker.build_spec(args)
        self.assertEqual(spec['profile'],'tablet-q90');self.assertEqual(Path(spec['output']).suffix,'.cbz')
        self.assertEqual(Path(spec['output']).parent.name,'CBZ')
        self.assertEqual(worker.build_spec(worker.parse_args(['--input','book.kfx']))['profile'],'kindle')
    def test_four_times_target_budget_is_enforced(self):
        imageutils.check_output_size((870,1280),4)
        with self.assertRaises(ValueError):imageutils.check_output_size((4000,4000),4)

    def test_tablet_enhance_recipe_tracks_art_model_and_source_art(self):
        tcfg = config.tablet_enhance_config()
        self.assertEqual(tcfg.art_model, config.TABLET_ART_MODEL_FILE)
        self.assertFalse(tcfg.source_art)
        self.assertIn("source_art", tcfg.signature())
        self.assertEqual(cache.recipe(tcfg)["art"]["model"], config.TABLET_ART_MODEL_FILE)
        scfg = config.EnhanceConfig(output_scale=4, fp16=False, source_art=True)
        self.assertIn("source_art_params", scfg.signature())
        self.assertIsNone(cache.recipe(scfg)["art"]["model"])
        self.assertNotEqual(cache.recipe_digest(cache.recipe(tcfg)), cache.recipe_digest(cache.recipe(scfg)))

    def test_numpy_pixel_hash_matches_legacy_rgb_hash(self):
        import hashlib
        from app import tablet
        for mode in ("L", "RGB"):
            raw = bytes((i * 37) % 256 for i in range(67 * 91 * (1 if mode == "L" else 3)))
            im = Image.frombytes(mode, (67, 91), raw)
            expected = hashlib.sha256(f"RGB:{im.width}:{im.height}:".encode("ascii") + im.convert("RGB").tobytes()).hexdigest()
            self.assertEqual(tablet.pixel_hash(im), expected)

class TabletPipelineTest(Harness):
    def setUp(self):
        super().setUp()
        self.source_raw=FakeBook.page_bytes;self.enhance_old=FakeEnhancer.enhance
        def raw(book,ref):
            buffer=io.BytesIO();Image.new('L',ref.size,180).save(buffer,format='PNG');return buffer.getvalue()
        def enhance(engine,image):
            result=self.enhance_old(engine,image)
            result.image=image.resize((round(image.width*engine.cfg.output_scale),round(image.height*engine.cfg.output_scale)))
            return result
        for patcher in (mock.patch.object(FakeBook,'page_bytes',new=raw),mock.patch.object(FakeEnhancer,'enhance',new=enhance)):
            patcher.start();self.addCleanup(patcher.stop)
    def test_q90_checks_webp_size_before_loading_models(self):
        old_open = FakeBook.open
        def wide_book(book, *args, **kwargs):
            info = old_open(book, *args, **kwargs)
            book.pages()[1].size = (4096, 720)
            return info
        with mock.patch.object(FakeBook, 'open', wide_book), mock.patch.object(pipeline, '_check_models') as models:
            with self.assertRaisesRegex(ValueError, '第 2 页.*16383'):
                self.run_job(profile='tablet-q90')
            models.assert_not_called()

    def test_lossless_uses_png_for_oversize_webp_page(self):
        from app import tablet
        with Image.new('L', (16384, 32), 73) as source:
            data, fmt, digest = tablet.encode_page(source, 'tablet-lossless', lambda: None)
            self.assertEqual(fmt, 'png')
            self.assertEqual(tablet.pixel_hash(source), digest)
            with Image.open(io.BytesIO(data)) as decoded:
                self.assertEqual(decoded.size, source.size)
                self.assertEqual(decoded.getextrema(), (73, 73))

    def test_full_q90_cbz_and_second_run_reuses_cache(self):
        result=self.run_job(profile='tablet-q90')
        target=Path(result['output']);self.assertEqual(target.suffix,'.cbz');self.assertEqual(target.parent.name,'CBZ')
        self.assertEqual(result['checks']['page_images_decoded'],3)
        with zipfile.ZipFile(target) as book:
            self.assertEqual([name for name in book.namelist() if name.endswith('.webp')],['0001.webp','0002.webp','0003.webp'])
            with Image.open(io.BytesIO(book.read('0001.webp'))) as page:self.assertEqual(page.size,(84,124))
        record=cache.read_json(Path(result['record']))
        self.assertEqual(record['profile'],'tablet-q90');self.assertFalse(record['recipe']['enhance']['fp16'])
        self.assertEqual(record['encode']['quality'],90)
        with mock.patch.object(FakeEnhancer,'__init__',side_effect=AssertionError('must reuse cache')):
            second=self.run_job(profile='tablet-q90',force=True)
        self.assertEqual(second['cached_pages'],3)
        self.assertFalse(list(self.out_dir.rglob('.cbz-pages-*')))
    def test_fast_png_cbz_checks_all_pages(self):
        result = self.run_job(profile='tablet-png')
        with zipfile.ZipFile(result['output']) as book:
            self.assertEqual(book.namelist()[1:], ['0001.png', '0002.png', '0003.png'])
        self.assertEqual(result['checks']['page_pixels_checked'], 3)
        self.assertTrue(cache.read_json(Path(result['record']))['encode']['lossless'])

    def test_subset_keeps_other_page_bytes_and_order(self):
        result=self.run_job(profile='tablet-q90',pages='2')
        self.assertEqual(result['enhanced_pages'],1)
        with zipfile.ZipFile(result['output']) as book:
            self.assertEqual(book.namelist()[1:],['0001.png','0002.webp','0003.png'])
            self.assertEqual(book.read('0001.png'),self.book.page_bytes(self.book.pages()[0]))
    def test_lossless_mode_preserves_enhanced_pixels(self):
        result=self.run_job(profile='tablet-lossless')
        with zipfile.ZipFile(result['output']) as book:
            name=next(name for name in book.namelist() if name.startswith('0001.'))
            with Image.open(io.BytesIO(book.read(name))) as image:
                self.assertEqual(image.convert('L').getextrema(),(180,180))
        self.assertTrue(result['checks']['archive_crc_verified'])
    def test_cancel_preserves_old_output_and_cleans_staging(self):
        target=paths.output_path_for(self.source,self.out_dir,'tablet-q90');target.parent.mkdir(parents=True)
        target.write_bytes(b'keep old');cancel=threading.Event()
        def emit(event):
            if event.get('t')=='page':cancel.set()
        with self.assertRaises(pipeline.JobCancelled):self.run_job(profile='tablet-q90',force=True,cancel=cancel,emit=emit)
        self.assertEqual(target.read_bytes(),b'keep old')
        self.assertFalse(list(target.parent.glob('*.partial.cbz')));self.assertFalse(list(target.parent.glob('.cbz-pages-*')))
    def test_verify_rejects_tampered_cbz(self):
        from app import tablet
        result=self.run_job(profile='tablet-q90');record=cache.read_json(Path(result['record']))
        target=Path(result['output'])
        with zipfile.ZipFile(target,'a') as book:book.writestr('extra.txt',b'changed')
        with self.assertRaises(kfxio.ValidationError):tablet.verify(target,record['tablet_manifest'],record['tablet_metadata'],record['source_sha256'],self.source)
    def test_cancel_at_verify_stage_keeps_old_output(self):
        target=paths.output_path_for(self.source,self.out_dir,'tablet-q90');target.parent.mkdir(parents=True)
        target.write_bytes(b'old before verify');cancel=threading.Event()
        def emit(event):
            if event.get('t')=='stage' and event.get('name')=='校验并发布':cancel.set()
        with self.assertRaises(pipeline.JobCancelled):self.run_job(profile='tablet-q90',force=True,cancel=cancel,emit=emit)
        self.assertEqual(target.read_bytes(),b'old before verify')
        self.assertFalse(list(target.parent.glob('*.partial.cbz')));self.assertFalse(list(target.parent.glob('.cbz-pages-*')))
    def test_spool_space_failure_preserves_old_output(self):
        target=paths.output_path_for(self.source,self.out_dir,'tablet-q90');target.parent.mkdir(parents=True)
        target.write_bytes(b'old before full disk')
        with mock.patch.object(pipeline,'_require_output_space',side_effect=pipeline.JobFailed('磁盘空间不足')):
            with self.assertRaises(pipeline.JobFailed):self.run_job(profile='tablet-q90',force=True)
        self.assertEqual(target.read_bytes(),b'old before full disk')
        self.assertFalse(list(target.parent.glob('.cbz-pages-*')))
    def test_invalid_profile_rejected(self):
        with self.assertRaises(pipeline.JobFailed):self.run_job(profile='unknown')

if __name__=='__main__':unittest.main()
