# -*- coding: utf-8 -*-
"""推理保护回归：纯 CPU 假模型、像素和取消探针，不加载真实权重。"""
from __future__ import annotations
import sys,unittest
from pathlib import Path
from unittest import mock
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app import config
from app.enhance import Enhancer,_is_mono

class StopRequested(RuntimeError):pass

def bare(text=True):
 e=object.__new__(Enhancer);e.cfg=config.EnhanceConfig(device='cpu',text_enable=text)
 e._device='cpu';e._half=False;e._log=lambda text:None;e._art_tile=512;e._art_pad=0;e._text_tile=512;e._text_pad=0
 e._art=e._text=None;e._det=None;e._free_cuda=lambda:None
 return e

class ColorProtectionTest(unittest.TestCase):
 def test_small_colored_patch_is_not_gray(self):
  a=np.full((1000,1000,3),255,dtype=np.uint8);a[50:130,50:130]=[255,0,0]
  self.assertFalse(_is_mono(a))
  e=bare(text=False);e._art_upscale=lambda im:(im.resize((2000,2000),Image.Resampling.NEAREST),512)
  result=e.enhance(Image.fromarray(a))
  self.assertEqual(result.image.mode,'RGB');self.assertEqual(result.image.getpixel((100,100)),(255,0,0))
 def test_actual_gray_and_low_channel_noise_remain_gray(self):
  a=np.full((40,40,3),128,dtype=np.uint8)
  self.assertTrue(_is_mono(a))
  a[:,:,0]+=1;self.assertTrue(_is_mono(a))

class OomRecoveryTest(unittest.TestCase):
 def test_retries_to_successful_smaller_tile(self):
  e=bare();calls=[]
  def run(tile):
   calls.append(tile)
   if tile>128:raise RuntimeError('CUDA out of memory')
   return 'ok'
  self.assertEqual(e._with_oom_retry(run,512,'画面'),('ok',128));self.assertEqual(calls,[512,256,128])
 def test_stops_at_minimum(self):
  e=bare();calls=[]
  def run(tile):calls.append(tile);raise RuntimeError('CUDA out of memory')
  with self.assertRaises(RuntimeError):e._with_oom_retry(run,256,'画面')
  self.assertEqual(calls,[256,128,64])
 def test_art_remembers_successful_tile_for_next_page(self):
  e=bare();calls=[]
  def tiled(data,tile,target):
   calls.append(tile)
   if tile>128:raise RuntimeError('CUDA out of memory')
   return Image.new('RGB',target)
  e._art_tiled_resize=tiled
  e._art_upscale(Image.new('RGB',(4,4)));e._art_upscale(Image.new('RGB',(4,4)))
  self.assertEqual(calls,[512,256,128,128]);self.assertEqual(e._art_tile,128)
 def test_text_remembers_safe_batch_size_and_tile(self):
  e=bare();calls=[]
  def batch(crops,tile):
   calls.append((len(crops),tile))
   if len(crops)>1:raise RuntimeError('CUDA out of memory')
   if tile>128:raise RuntimeError('CUDA out of memory')
   return [Image.new('RGB',(256,512))]
  e._text_strips_same_size=batch
  def single(crop,tile):
   if tile>128:raise RuntimeError('CUDA out of memory')
   return Image.new('RGB',(256,512))
  e._text_strip=single
  crops=[Image.new('RGB',(20,40)) for _ in range(4)]
  patches,tile=e._text_strips(crops,512);first=len(calls)
  patches2,tile2=e._text_strips(crops,e._text_tile)
  self.assertEqual((len(patches),tile,len(patches2),tile2),(4,128,4,128))
  self.assertTrue(all(n==1 and t==128 for n,t in calls[first:]),calls[first:])

class CancelProtectionTest(unittest.TestCase):
 def test_constructor_cancels_before_model_loading(self):
  def stop():raise StopRequested('stop')
  with mock.patch.object(Enhancer,'_load_models') as load:
   with self.assertRaises(StopRequested):Enhancer(cancel=stop)
   load.assert_not_called()
 def test_single_tile_checks_after_forward(self):
  e=bare();flag=[False]
  def cancel():
   if flag[0]:raise StopRequested('stop')
  e._cancel=cancel;calls=[]
  def model(t):calls.append(1);flag[0]=True;return t
  with self.assertRaises(StopRequested):e._tiled(model,torch.zeros(1,3,8,8),4,0,1,lambda t:t[0].permute(1,2,0).numpy())
  self.assertEqual(len(calls),1)
 def test_batch_tile_checks_after_forward(self):
  e=bare();flag=[False]
  def cancel():
   if flag[0]:raise StopRequested('stop')
  e._cancel=cancel
  def model(t):flag[0]=True;return t
  with self.assertRaises(StopRequested):e._tiled_batch(model,torch.zeros(2,3,8,8),4,0,1,lambda t:t.permute(0,2,3,1).numpy())
 def test_cancel_error_is_not_retried_as_oom(self):
  e=bare();calls=[];flag=[False]
  def stop():
   if flag[0]:raise StopRequested('cancel after out of memory warning')
  e._cancel=stop
  def run(tile):calls.append(tile);flag[0]=True;e._check_cancel()
  with self.assertRaises(StopRequested):e._with_oom_retry(run,512,'画面')
  self.assertEqual(calls,[512])
 def test_per_call_cancel_restores_constructor_callback(self):
  e=bare(text=False);default=lambda:None;e._cancel=default
  def stop():raise StopRequested('stop')
  with self.assertRaises(StopRequested):e.enhance(Image.new('RGB',(4,4)),cancel=stop)
  self.assertIs(e._cancel,default)

class LoadingProtectionTest(unittest.TestCase):
 def test_text_disabled_only_loads_art(self):
  e=bare(text=False);calls=[]
  e._load_art_model=lambda:calls.append('art') or object();e._load_text_model=lambda:calls.append('text') or object();e._build_detector=lambda:calls.append('det') or object()
  e._load_models();self.assertEqual(calls,['art'])
 def test_forced_cuda_never_silently_returns_cpu(self):
  e=bare();e.cfg=config.EnhanceConfig(device='cuda')
  with mock.patch('torch.cuda.is_available',return_value=False):
   with self.assertRaises(RuntimeError):e._pick_device()

class FullCompositionTest(unittest.TestCase):
 def test_real_composition_path_has_feathering_and_polygon_protection(self):
  e=bare(text=True)
  page=Image.new('RGB',(100,100),'white');page.putpixel((0,0),(255,0,0))
  e._art_upscale=lambda im:(Image.new('RGB',(200,200),(20,40,60)),512)
  e._candidates=lambda im:[{'accepted':True,'box':[10,10,90,90],'polygon':[[50,10],[90,50],[50,90],[10,50]]}]
  e._text_strips=lambda crops,tile:([Image.new('RGB',(320,320),'white')],tile)
  result=e.enhance(page)
  self.assertEqual(result.image.size,(200,200))
  self.assertEqual(result.image.getpixel((25,25)),(20,40,60))
  self.assertEqual(result.image.getpixel((100,100)),(255,255,255))
  self.assertEqual(len(result.regions),1)

 def test_hollow_mask_split_and_morph_close_halo_protection(self):
  u_mask=np.zeros((120,100),dtype=np.uint8)
  u_mask[10:110,10:28]=255
  u_mask[10:110,72:90]=255
  u_mask[98:106,28:72]=255
  pieces=Enhancer._split_hollow_mask(u_mask)
  self.assertGreaterEqual(len(pieces),2)
  e=bare(text=True);e.cfg=config.tablet_enhance_config(device='cpu')
  self.assertEqual(e._strip_size(Image.new('RGB',(120,160))),(120,160))
  crop_arr=np.full((60,60,3),110,dtype=np.uint8)
  crop_arr[16:44,16:44]=245
  crop_arr[24:36,24:36]=15
  mask=e._compose_mask(Image.fromarray(crop_arr),{'box':[0,0,60,60],'polygon':[[0,0],[60,0],[60,60],[0,60]]},(240,240),4.0,4.0)
  self.assertEqual(mask.getpixel((8,8)),0)
  self.assertGreater(mask.getpixel((120,120)),240)

 def test_bucket_size_and_precomputed_candidates_path(self):
  e=bare(text=True);e.cfg=config.tablet_enhance_config(device='cpu');e._text_bf16=False
  self.assertEqual(e._bucket_size((64,135)),(64,160))
  self.assertEqual(e._bucket_size((64,290)),(64,320))
  self.assertEqual(e._bucket_size((180,64)),(192,64))
  # 单个条带的桶不应把全局批次上限锁死为 1
  seen=[]
  def fake_fwd(crops,sizes,bsize,tile):
   seen.append(len(crops))
   return [Image.new('RGB',(w*4,h*4)) for w,h in sizes]
  e._text_strips_bucket_forward=fake_fwd
  e._text_strips_bucketed([Image.new('RGB',(20,40))],[(64,128)],(64,128),512)
  e._text_strips_bucketed([Image.new('RGB',(20,40)) for _ in range(4)],[(64,128)]*4,(64,128),512)
  self.assertEqual(seen,[1,4])
  e._art_upscale=lambda im:(Image.new('RGB',(400,400),(20,40,60)),512)
  e._candidates=lambda im:(_ for _ in ()).throw(AssertionError('must use precomputed candidates'))
  result=e.enhance(Image.new('RGB',(100,100),'white'),precomputed_candidates=([],0.123))
  self.assertTrue(result.notes.get('detect_prefetched'))
  self.assertEqual(result.timings['detect'],0.123)

 def test_inverted_dark_bg_text_candidate_and_compose_branch(self):
  e=bare(text=True);e.cfg=config.tablet_enhance_config(device='cpu');e._text_bf16=False
  # 构造黑底白字框（p10=5, dark_bg~0.75, bright_fg~0.25）
  arr=np.full((100,100,3),5,dtype=np.uint8)
  arr[25:75,20:80]=5
  arr[35:65,30:55]=245
  page=Image.fromarray(arr)
  poly=np.array([[10,20],[90,20],[90,80],[10,80]],dtype=np.float32)
  e._detect_raw=lambda rgb:[(poly,0.92)]
  rows=e.analyze_boxes(page)
  self.assertEqual(len(rows),1)
  self.assertTrue(rows[0]['accepted'])
  self.assertTrue(rows[0]['inverted'])
  # 确认送入 TextBSR 的裁片已被反色为白底黑字，且最终贴回又反色回黑底白字
  seen_means=[]
  def fake_bucket(crops,sizes,bsize,tile):
   seen_means.append(float(np.asarray(crops[0]).mean()))
   return [Image.new('RGB',(w*4,h*4),(240,240,240)) for w,h in sizes],tile
  e._art_upscale=lambda im:(Image.new('RGB',(400,400),(5,5,5)),512)
  e._text_strips_bucketed=fake_bucket
  res=e.enhance(page)
  self.assertEqual(res.notes.get('inverted_text_regions'),1)
  self.assertGreater(seen_means[0],150.0)
  self.assertLess(res.image.getpixel((180,200)),30)

if __name__=='__main__':unittest.main()
