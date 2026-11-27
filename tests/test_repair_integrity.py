import unittest,tempfile,hashlib,io,sys,json,types
from pathlib import Path
from unittest import mock
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'runtime')]
from app import pipeline,cache,config,paths
from tests.test_pipeline_flow import Harness,FakeEnhancer

class IntegrityTest(unittest.TestCase):
 def test_wrong_weights_rejected_even_when_large(self):
  with tempfile.TemporaryDirectory() as t:
   folder=Path(t);target=folder/'model.pth';target.write_bytes(b'a'*(1024*1024+1))
   entry={'file':'model.pth','sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'desc':'test'}
   with mock.patch.object(paths,'MODELS',folder),mock.patch.object(config,'MODELS',(entry,)):
    pipeline._check_models();target.write_bytes(b'b'*(1024*1024+1))
    with self.assertRaisesRegex(pipeline.JobFailed,'SHA-256'):pipeline._check_models()
 def test_invalid_cache_size_is_miss(self):
  from PIL import Image
  with tempfile.TemporaryDirectory() as t:
   c=cache.PageCache('a'*64,cache.recipe(config.DEFAULT_ENHANCE),Path(t));buf=io.BytesIO();Image.new('RGB',(4,4)).save(buf,format='PNG')
   c.store('key',buf.getvalue(),(4,4),[],False,0,0)
   info=cache.read_json(c.meta_path('key'));info['size']=123;cache.write_json_atomic(c.meta_path('key'),info)
   self.assertIsNone(c.lookup('key'))

class ControlPipeTest(unittest.TestCase):
 def test_gui_eof_cancels_but_cli_eof_does_not(self):
  import threading
  from app import worker
  for controlled in (True,False):
   event=threading.Event()
   with mock.patch.object(worker,'_CANCEL',event),mock.patch.object(worker,'_GUI_CONTROLLED',controlled,create=True),mock.patch.object(worker.os,'read',return_value=b''),mock.patch.object(worker.os,'set_blocking'),mock.patch.object(worker.time,'sleep'):
    worker._stdin_watch()
   self.assertEqual(event.is_set(),controlled)

class DetectorConfigTest(unittest.TestCase):
 def test_detection_config_is_part_of_recipe(self):
  with tempfile.TemporaryDirectory() as t:
   deps=Path(t);cfg=deps/'rapidocr_onnxruntime/config.yaml';cfg.parent.mkdir(parents=True)
   with mock.patch.object(paths,'DEPS',deps):
    cfg.write_text('Det: {thresh: 0.3}',encoding='utf-8');first=cache.recipe_digest(cache.recipe(config.DEFAULT_ENHANCE))
    cfg.write_text('Det: {thresh: 0.9}',encoding='utf-8');second=cache.recipe_digest(cache.recipe(config.DEFAULT_ENHANCE))
   self.assertNotEqual(first,second)

class PipelineGuardTest(Harness):
 def test_force_cuda_does_not_fallback(self):
  class Engine(FakeEnhancer):
   def __init__(self,cfg=None,log=None,cancel=None):
    if cfg.device=='cuda':raise RuntimeError('CUDA driver initialization failed')
    super().__init__(cfg,log,cancel)
  module=types.ModuleType('app.enhance');module.Enhancer=Engine
  with mock.patch.dict(sys.modules,{'app.enhance':module}):
   with self.assertRaises(pipeline.JobFailed):self.run_job(device='cuda')
  self.assertFalse(self.output_path().exists())
 def test_cancel_inside_model_reaches_pipeline(self):
  class Engine(FakeEnhancer):
   def __init__(self,cfg=None,log=None,cancel=None):super().__init__(cfg,log,cancel);self.check=cancel
   def enhance(self,image):raise pipeline.JobCancelled('tile boundary')
  module=types.ModuleType('app.enhance');module.Enhancer=Engine
  with mock.patch.dict(sys.modules,{'app.enhance':module}):
   with self.assertRaises(pipeline.JobCancelled):self.run_job()
  self.assertFalse(self.output_path().exists())
 def test_cpu_constructor_failure_keeps_completed_page(self):
  class Engine(FakeEnhancer):
   def __init__(self,cfg=None,log=None,cancel=None):
    if cfg.device=='cpu':raise RuntimeError('CPU initialization failed')
    super().__init__(cfg,log,cancel);self.device='cuda';self.n=0
   def enhance(self,image):
    self.n+=1
    if self.n>=2:raise RuntimeError('CUDA error: illegal memory access')
    return super().enhance(image)
  module=types.ModuleType('app.enhance');module.Enhancer=Engine
  with mock.patch.dict(sys.modules,{'app.enhance':module}):result=self.run_job()
  self.assertTrue(result['ok']);self.assertEqual(result['failed_pages'],[2,3])

if __name__=='__main__':unittest.main()
