"""缓存非强制、跨阶段取消和分盘空间预算。故障注入只影响临时目录。"""
from pathlib import Path
import sys,tempfile,unittest
from types import SimpleNamespace
from unittest import mock

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'runtime')]
from app import pipeline,cache,paths,config,kfxio
from tests.test_pipeline_flow import Harness,FakeBook
from tests.test_kfxio import SAMPLE,HAS_SAMPLE


class CacheFallbackTest(Harness):
    def test_unwritable_cache_does_not_block_writable_output(self):
        with mock.patch.object(cache.PageCache,'ensure',side_effect=PermissionError('readonly cache')):
            result=self.run_job()
        self.assertTrue(result['ok']);self.assertEqual(result['enhanced_pages'],3)
        self.assertEqual(result['cache_mode'],'read-only')
        self.assertTrue(self.output_path().exists())

    def test_output_lock_is_independent_of_unwritable_data(self):
        bad=self.tmp/'readonly-data';real=cache.CacheLock
        def lock(root,**kwargs):
            if Path(root).is_relative_to(bad):raise PermissionError('data is readonly')
            return real(root,**kwargs)
        with mock.patch.object(paths,'CACHE',bad/'cache'),mock.patch.object(cache,'CacheLock',side_effect=lock):
            self.assertTrue(self.run_job()['ok'])

    def test_low_cache_disk_keeps_existing_hits(self):
        self.run_job();actual_cache=paths.CACHE
        def usage(folder):return SimpleNamespace(free=0 if Path(folder).is_relative_to(actual_cache) else 10**12)
        with mock.patch.object(pipeline,'_volume_id',side_effect=lambda p:'cache' if Path(p).is_relative_to(actual_cache) else 'output',create=True),mock.patch.object(pipeline.shutil,'disk_usage',side_effect=usage):
            result=self.run_job(force=True)
        self.assertEqual(result['cached_pages'],3);self.assertEqual(result['cache_mode'],'read-only')

    def test_low_cache_disk_stops_new_cache_writes(self):
        actual_cache=paths.CACHE;actual_cache.mkdir(parents=True)
        def usage(folder):return SimpleNamespace(free=0 if Path(folder).is_relative_to(actual_cache) else 10**12)
        with mock.patch.object(pipeline,'_volume_id',side_effect=lambda p:'cache' if Path(p).is_relative_to(actual_cache) else 'output',create=True),mock.patch.object(pipeline.shutil,'disk_usage',side_effect=usage):
            result=self.run_job()
        self.assertTrue(result['ok']);self.assertEqual(list(actual_cache.rglob('*.png')),[])

    def test_shared_volume_budgets_output_and_cache_together(self):
        refs=FakeBook(self.source).pages()
        free=self.source.stat().st_size+pipeline._estimate_output_bytes(refs)+1
        with mock.patch.object(pipeline.shutil,'disk_usage',return_value=SimpleNamespace(free=free)):
            result=self.run_job()
        self.assertTrue(result['ok']);self.assertEqual(result['cache_mode'],'read-only')
        self.assertEqual(list(paths.CACHE.rglob('*.png')),[])

    def test_exact_output_space_checked_before_writing_candidate(self):
        with mock.patch.object(pipeline.shutil,'disk_usage',return_value=SimpleNamespace(free=32)):
            with self.assertRaisesRegex(pipeline.JobFailed,'输出.*空间|空间.*输出'):self.run_job()
        self.assertFalse(self.output_path().exists())
        self.assertEqual(list(self.out_dir.glob('*.partial.kfx')),[])

    def test_cache_stops_writing_if_output_reserve_becomes_tight_mid_job(self):
        output_reserve=self.source.stat().st_size+pipeline._estimate_output_bytes(FakeBook(self.source).pages())
        state={'free':10**12}
        def emit(event):
            self.events.append(event)
            if event.get('t')=='page' and event.get('done')==1:state['free']=output_reserve+1
        with mock.patch.object(pipeline.shutil,'disk_usage',side_effect=lambda p:SimpleNamespace(free=state['free'])):
            result=self.run_job(emit=emit)
        self.assertTrue(result['ok']);self.assertEqual(result['cache_mode'],'read-only')
        self.assertEqual(len(list(paths.CACHE.rglob('*.png'))),1)


class EarlyCancellationTest(Harness):
    def test_already_cancelled_skips_book_and_models(self):
        with mock.patch.object(pipeline,'_check_models',wraps=pipeline._check_models) as models:
            with self.assertRaises(pipeline.JobCancelled):self.run_job(cancel=lambda:True)
        models.assert_not_called();self.assertIsNone(self.book)

    def test_inspect_observes_cancellation(self):
        with self.assertRaises(pipeline.JobCancelled):self.run_job(inspect=True,cancel=lambda:True)
        self.assertIsNone(self.book)

    def test_cancel_at_verification_never_publishes(self):
        state={'stop':False}
        def emit(event):
            self.events.append(event)
            if event.get('t')=='stage' and event.get('name')=='校验并发布':state['stop']=True
        with self.assertRaises(pipeline.JobCancelled):self.run_job(cancel=lambda:state['stop'],emit=emit)
        self.assertFalse(self.output_path().exists())


class IOCancellationTest(unittest.TestCase):
    def test_companion_directory_scan_can_be_cancelled(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'book.kfx';source.write_bytes(b'CONT')
            sidecar=source.with_suffix('.sdr');sidecar.mkdir()
            for index in range(5):(sidecar/f'note-{index}.txt').write_text('note',encoding='utf-8')
            calls=[]
            def stop():
                calls.append(True)
                if len(calls)>=4:raise pipeline.JobCancelled('directory scan')
            book=kfxio.KfxBook(source)
            try:
                with self.assertRaises(pipeline.JobCancelled):book.open(cancel_check=stop)
            finally:book.close()

    def test_hash_checks_cancel_between_chunks(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'data.bin';path.write_bytes(b'a'*(cache.CHUNK+1));calls=[]
            def stop():
                calls.append(True)
                if len(calls)>=3:raise pipeline.JobCancelled('chunk stop')
            with self.assertRaises(pipeline.JobCancelled):cache.file_sha256(path,cancel_check=stop)

    def test_cancelled_atomic_write_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'existing.bin';path.write_bytes(b'original')
            def stop():raise pipeline.JobCancelled('write stop')
            with self.assertRaises(pipeline.JobCancelled):cache.atomic_write_bytes(path,b'new',cancel_check=stop)
            self.assertEqual(path.read_bytes(),b'original');self.assertEqual(list(Path(folder).glob('*.tmp')),[])

    def test_cancellation_mid_write_removes_temp_and_preserves_old_target(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'existing.bin';path.write_bytes(b'original');calls=[]
            def stop():
                calls.append(True)
                if len(calls)>=3:raise pipeline.JobCancelled('mid write')
            with self.assertRaises(pipeline.JobCancelled):cache.atomic_write_bytes(path,b'x'*(cache.CHUNK+1),cancel_check=stop)
            self.assertEqual(path.read_bytes(),b'original');self.assertEqual(list(Path(folder).glob('*.tmp')),[])


@unittest.skipUnless(HAS_SAMPLE,'需要真实样书')
class BookCancellationTest(unittest.TestCase):
    def limited_validation(self):
        count={'n':0};original=kfxio._resource_image_size
        def image(*args,**kwargs):
            result=original(*args,**kwargs);count['n']+=1;return result
        def stop():
            if count['n']>=3:raise pipeline.JobCancelled('image stop')
        return count,image,stop

    def test_open_cancels_during_page_validation_and_closes(self):
        count,image,stop=self.limited_validation();book=kfxio.KfxBook(SAMPLE)
        try:
            with mock.patch.object(kfxio,'_resource_image_size',side_effect=image):
                with self.assertRaises(pipeline.JobCancelled):book.open(cancel_check=stop)
            self.assertLessEqual(count['n'],4);self.assertIsNone(book.book)
        finally:book.close()

    def test_verify_propagates_page_cancellation(self):
        with tempfile.TemporaryDirectory() as folder:
            book=kfxio.KfxBook(SAMPLE);book.open()
            try:
                nav=book.navigation_snapshot();expected={'pages':[p.name for p in book.pages()],'images':{},'thumbs':{},'asin':book.identity['asin']}
                path=Path(folder)/'candidate.kfx';book.write_single_kfx(path)
            finally:book.close()
            count,image,stop=self.limited_validation()
            with mock.patch.object(kfxio,'_resource_image_size',side_effect=image):
                with self.assertRaises(pipeline.JobCancelled):kfxio.verify(path,expected,nav,cache.file_sha256(SAMPLE),SAMPLE,cancel_check=stop)
            self.assertLessEqual(count['n'],4)


if __name__=='__main__':unittest.main()
