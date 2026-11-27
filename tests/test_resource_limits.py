"""文字批处理资源上限与检测运行包体积。"""
from pathlib import Path
import sys,unittest
from unittest import mock
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from PIL import Image
from app import config
from tests.test_enhance_guards import bare


class TextBatchTest(unittest.TestCase):
    def engine(self):
        engine=bare();engine.calls=[]
        def batch(crops,tile):
            engine.calls.append(len(crops))
            return [Image.new('RGB',(8,8)) for _ in crops]
        engine._text_strips_same_size=batch
        return engine

    def test_verified_single_crop_execution_policy_is_preserved(self):
        engine=self.engine();crop=Image.new('RGB',(16,32))
        engine._text_strips([crop],512);engine._text_strips([crop]*4,512)
        self.assertEqual(engine.calls,[1,1,1,1,1])

    def test_batch_size_is_capped_before_numpy_and_gpu_allocation(self):
        engine=self.engine();crop=Image.new('RGB',(16,32))
        with mock.patch.object(config,'TEXT_MAX_BATCH',4,create=True):
            result,_=engine._text_strips([crop]*11,512)
        self.assertEqual(len(result),11);self.assertTrue(all(size<=4 for size in engine.calls),engine.calls)

    def test_large_strips_limit_host_output_buffer(self):
        engine=self.engine();crop=Image.new('RGB',(16,320))
        per_strip=64*(320*64//16)*4*4*3
        with mock.patch.object(config,'TEXT_MAX_BATCH',8,create=True),mock.patch.object(config,'TEXT_BATCH_OUTPUT_BYTES',per_strip*2,create=True):
            result,_=engine._text_strips([crop]*5,512)
        self.assertEqual(len(result),5);self.assertTrue(all(size<=2 for size in engine.calls),engine.calls)


class DetectorPackageTest(unittest.TestCase):
    def test_detector_runtime_has_cpu_provider_and_no_unused_gpu_provider(self):
        import onnxruntime
        providers=onnxruntime.get_available_providers()
        self.assertIn('CPUExecutionProvider',providers)
        self.assertNotIn('CUDAExecutionProvider',providers)
        self.assertNotIn('TensorrtExecutionProvider',providers)

    def test_detector_runtime_package_stays_under_100_mib(self):
        import onnxruntime
        folder=Path(onnxruntime.__file__).resolve().parent
        size=sum(path.stat().st_size for path in folder.rglob('*') if path.is_file())
        self.assertLess(size,100*1024*1024)


if __name__=='__main__':unittest.main()
