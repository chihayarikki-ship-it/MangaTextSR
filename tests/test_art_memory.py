"""按完整横带做水平滤波，验证接缝、全局纵向滤波、取消和重试。"""
from pathlib import Path
import sys, unittest
from unittest import mock
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.enhance import ART_SCALE, _art_to_uint8
from tests.test_enhance_guards import bare, StopRequested


class ArtMemoryTest(unittest.TestCase):
    def data(self, width, height):
        array=np.random.default_rng(41).integers(0,256,(height,width,3),dtype=np.uint8)
        return torch.from_numpy(array.transpose(2,0,1).copy()).unsqueeze(0).float()/255

    def engine(self):
        engine=bare(text=False);engine._art_pad=2
        # 有邻域依赖，避免只验证最近邻的简单特例。
        def model(data):
            padded=torch.nn.functional.pad(data,(1,1,1,1),mode='replicate')
            smooth=torch.nn.functional.avg_pool2d(padded,3,stride=1)
            return torch.nn.functional.interpolate(smooth,scale_factor=4,mode='nearest')
        engine._art=model
        return engine

    def test_matches_full_resize_for_odd_sizes_edges_and_band_seams(self):
        engine=self.engine()
        for width,height,tile,target in [(19,23,8,(38,46)),(19,23,8,(76,92)),(31,17,7,(17,11)),(1,17,5,(2,34)),(7,3,64,(14,6)),(5,9,4,(3,5))]:
            with self.subTest(size=(width,height),tile=tile,target=target):
                data=self.data(width,height)
                full=engine._tiled(engine._art,data,tile,2,ART_SCALE,_art_to_uint8)
                expected=Image.fromarray(full).resize(target,Image.Resampling.LANCZOS)
                actual=engine._art_tiled_resize(data,tile,target)
                self.assertTrue(np.array_equal(np.asarray(actual),np.asarray(expected)))

    def test_host_array_never_allocates_full_four_times_page(self):
        engine=self.engine();data=self.data(37,41);real=np.zeros;shapes=[]
        def allocate(shape,*args,**kwargs):
            shapes.append(shape)
            return real(shape,*args,**kwargs)
        with mock.patch('app.enhance.np.zeros',side_effect=allocate):
            result=engine._art_tiled_resize(data,8,(74,82))
        self.assertEqual(result.size,(74,82))
        self.assertTrue(shapes)
        self.assertTrue(all(shape[0]<=8*4 for shape in shapes),shapes)

    def test_cancel_after_forward_prevents_next_tile(self):
        engine=self.engine();calls=[];stopped=[False]
        def check():
            if stopped[0]:raise StopRequested('stop')
        model=engine._art
        def stop_after_first(data):
            calls.append(1);stopped[0]=True
            return model(data)
        engine._art=stop_after_first;engine._cancel=check
        with self.assertRaises(StopRequested):engine._art_tiled_resize(self.data(19,23),8,(38,46))
        self.assertEqual(len(calls),1)

    def test_failure_in_later_band_restarts_without_partial_pixels(self):
        engine=self.engine();data=self.data(17,23);calls=[];failed=[False];model=engine._art
        def fail_once(value):
            calls.append(value.shape)
            if len(calls)==4 and not failed[0]:
                failed[0]=True
                raise RuntimeError('CUDA out of memory')
            return model(value)
        engine._art=fail_once
        # tile 128 可重试到 64；使用较大高度确保错误发生在后续横带。
        data=self.data(17,401)
        actual,tile=engine._with_oom_retry(lambda size:engine._art_tiled_resize(data,size,(34,802)),128,'画面')
        self.assertTrue(failed[0]);self.assertEqual(tile,64)
        engine._art=model
        full=engine._tiled(model,data,64,2,4,_art_to_uint8)
        expected=Image.fromarray(full).resize((34,802),Image.Resampling.LANCZOS)
        self.assertTrue(np.array_equal(np.asarray(actual),np.asarray(expected)))


if __name__=='__main__':unittest.main()
