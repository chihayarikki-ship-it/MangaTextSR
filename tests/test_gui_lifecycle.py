"""Qt lifecycle regressions; offscreen and fake workers, no desktop or GPU."""
from __future__ import annotations
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import sys,tempfile,unittest
from pathlib import Path
from unittest import mock
ROOT=Path(__file__).resolve().parents[1]
for entry in (str(ROOT),str(ROOT/'runtime')):
 if entry not in sys.path:sys.path.insert(0,entry)
from PySide6.QtCore import QObject,Signal
from app import gui,queue

class FakeClient(QObject):
 event=Signal(object);raw=Signal(str);failed=Signal(str);finished=Signal(int);started=Signal()
 instances=[]
 fail_jobs=False
 emit_finished_on_failure=False
 def __init__(self,parent=None):
  super().__init__(parent);self.args=[];self.running=False;self.__class__.instances.append(self)
 def start(self,args,pipeline=None):
  self.args=list(args)
  if '--precheck' not in self.args and self.fail_jobs:
   self.failed.emit('fake start failure')
   if self.emit_finished_on_failure:self.finished.emit(-1)
   return False
  self.running=True;return True
 def is_running(self):return self.running
 def kill_now(self):self.running=False
 def deleteLater(self):pass
 def dismiss_watchdog(self):pass
 def stop_and_wait(self,*args):self.running=False;return True
 def cancel(self):self.running=False;return True

class GuiLifecycleTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.app=gui.create_application([])
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
  self.books=[]
  for name in ['A','B']:
   p=self.root/(name+'.kfx');p.write_bytes(b'CONT');self.books.append(p)
  FakeClient.instances=[];FakeClient.fail_jobs=False;FakeClient.emit_finished_on_failure=False
  self.scheduled=[]
  for patcher in [mock.patch.object(gui,'WorkerClient',FakeClient),mock.patch.object(gui.QTimer,'singleShot',side_effect=lambda ms,fn:self.scheduled.append(fn)),mock.patch.object(gui.MainWindow,'_warn'),mock.patch.object(gui.MainWindow,'_show_error'),mock.patch.object(gui.MainWindow,'_notify_done'),mock.patch.object(gui.QMessageBox,'warning'),mock.patch.object(gui.QMessageBox,'information')]:
   patcher.start();self.addCleanup(patcher.stop)
  self.window=gui.MainWindow()
 def tearDown(self):
  self.window._queue_active=False;self.window._closing=True;self.window._state='idle';self.window.close();self.window.deleteLater();self.tmp.cleanup()
 def select(self,index=0):
  self.window.set_input_file(self.books[index]);self.window.output_edit.setText(str(self.root/'out'));self.window._auto_output_dir=False;self.window._update_target()
 def launch_two(self):
  self.window._queue.add(self.books);self.select();self.window._precheck_settled=True;self.window._start(False)
 def test_failed_start_settles_queue_and_advances_once(self):
  FakeClient.fail_jobs=True;self.launch_two()
  self.assertEqual([item.state for item in self.window._queue],[queue.FAILED,queue.PENDING])
  advances=[fn for fn in self.scheduled if getattr(fn,'__name__','')=='_queue_advance']
  self.assertEqual(len(advances),1)
 def test_failed_and_finished_do_not_double_settle(self):
  FakeClient.fail_jobs=True;FakeClient.emit_finished_on_failure=True;self.launch_two()
  advances=[fn for fn in self.scheduled if getattr(fn,'__name__','')=='_queue_advance']
  self.assertEqual(len(advances),1)
 def test_overwrite_completed_current_book_requeues_it(self):
  self.select();self.window._queue.add([self.books[0]]);self.window._queue.mark(0,queue.DONE);self.window._state='done';self.window._precheck_settled=True
  self.window._start(True)
  jobs=[c for c in FakeClient.instances if '--input' in c.args]
  self.assertEqual(len(jobs),1);self.assertIn('--force',jobs[0].args)
 def test_batch_overwrite_applies_only_to_confirmed_book(self):
  self.window._queue.add(self.books)
  self.select()
  a=self.window._output_path
  b=gui.paths.output_path_for(self.books[1],a.parent,self.window._profile_value())
  a.parent.mkdir(parents=True)
  for target in (a,b):target.write_bytes(b'previous')
  self.window._precheck_settled=True
  with mock.patch.object(gui.QMessageBox,'question',return_value=gui.QMessageBox.StandardButton.Yes):
   self.window._on_overwrite_clicked()
  jobs=[client for client in FakeClient.instances if '--input' in client.args]
  self.assertEqual(len(jobs),1)
  self.assertIn('--force',jobs[0].args)
  jobs[0].finished.emit(1)
  self.window._queue_advance()
  self.window._precheck_settled=True
  self.window._precheck_then_start()
  self.assertEqual(self.window._queue[1].state,queue.SKIPPED)
  self.assertEqual(b.read_bytes(),b'previous')
 def test_old_precheck_events_cannot_change_new_book(self):
  self.select(0);old=self.window._prechecker;self.select(1)
  old.event.emit({'t':'stage','pages':777})
  self.assertEqual(self.window._total_pages,0)
  self.assertFalse(self.window._precheck_settled)
 def test_old_precheck_finished_cannot_settle_new_book(self):
  self.select(0);old=self.window._prechecker;self.select(1);current=self.window._prechecker
  old.finished.emit(1)
  self.assertIs(self.window._prechecker,current);self.assertFalse(self.window._precheck_settled)
 def test_new_book_gets_its_own_precheck_timeout(self):
  self.window._queue.add(self.books);self.select();self.window._queue_active=True;self.window._queue_index=0;self.window._queue_start_deadline=1
  with mock.patch.object(gui.time,'time',return_value=100):self.window._queue_advance()
  self.assertGreater(self.window._queue_start_deadline,100)
  self.assertFalse(any('--input' in c.args for c in FakeClient.instances))
 def test_encoding_selection_reaches_worker(self):
  self.window.profile_combo.setCurrentIndex(self.window.profile_combo.findData('kindle'))
  self.select();self.window.encoding_combo.setCurrentIndex(1);self.window._precheck_settled=True;self.window._start(False)
  job=next(client for client in FakeClient.instances if '--input' in client.args)
  self.assertEqual(job.args[job.args.index('--encoding')+1],'lossless-small')
  self.assertFalse(self.window.encoding_combo.isEnabled())
 def test_default_encoding_keeps_jpeg_compatibility(self):
  self.assertEqual(self.window.encoding_combo.currentData(),'jpeg')
 def test_tablet_default_mode_and_worker_arguments(self):
  self.assertEqual(self.window.profile_combo.currentData(),'tablet-balanced')
  self.select();self.window._precheck_settled=True;self.window._start(False)
  job=next(client for client in FakeClient.instances if '--input' in client.args)
  self.assertEqual(job.args[job.args.index('--profile')+1],'tablet-balanced')
  self.assertEqual(Path(job.args[job.args.index('--output')+1]).suffix,'.cbz')
  self.assertFalse(self.window.profile_combo.isEnabled())
 def test_switch_profile_updates_format_folder_and_target(self):
  self.window.set_input_file(self.books[0])
  self.assertEqual(self.window._output_path.parent.name,'CBZ')
  self.window.profile_combo.setCurrentIndex(2)
  self.assertEqual(self.window._output_path.suffix,'.kfx');self.assertEqual(self.window._output_path.parent.name,'KFX')
 def test_folder_picker_queues_kfx_inputs(self):
  with mock.patch.object(gui.QFileDialog,'getExistingDirectory',return_value=str(self.root)):
   self.window._pick_input_folder()
  self.assertEqual(len(self.window._queue),0)
  scanner=self.window._scanner
  self.assertIn('--classify',scanner.args)
  for file,kind,pages in [(self.books[0],'text',0),(self.books[1],'comic',2)]:
   scanner.event.emit({'t':'stage','name':'书籍筛选','file':str(file),'kind':kind,'pages':pages})
  scanner.finished.emit(0)
  self.assertEqual([item.source for item in self.window._queue],[self.books[1]])
  self.assertIn('跳过文字书 1 本',self.window._status.currentMessage())
 def test_clean_obsolete_cache_button_clears_old_and_keeps_current(self):
  old_dir=self.root/'cache'/'oldbook';old_dir.mkdir(parents=True)
  (old_dir/'x.png').write_bytes(b'1234'*50)
  (old_dir/'x.json').write_text('{"recipe_body":{"pipeline_version":"3.1.1"}}',encoding='utf-8')
  with mock.patch.object(gui.paths,'CACHE',self.root/'cache'),\
       mock.patch.object(gui.QMessageBox,'question',return_value=gui.QMessageBox.StandardButton.Yes),\
       mock.patch.object(gui.QMessageBox,'information') as info_box:
   self.window._on_clean_cache_clicked()
  self.assertFalse(old_dir.exists())
  info_box.assert_called_once()
  self.assertIn('已清理 1 页旧版缓存',self.window._status.currentMessage())
 def test_multi_book_start_uses_persistent_batch_worker(self):
  import json
  self.window._queue.add(self.books)
  self.select(0)
  self.window._precheck_settled=True
  self.window._start(False)
  batch_jobs=[c for c in FakeClient.instances if '--batch' in c.args]
  self.assertEqual(len(batch_jobs),1)
  manifest_path=Path(batch_jobs[0].args[batch_jobs[0].args.index('--batch')+1])
  entries=json.loads(manifest_path.read_text(encoding='utf-8'))
  self.assertEqual([e['index'] for e in entries],[0,1])
  batch_jobs[0].event.emit({'t':'batch_item','index':0,'state':'running','input':str(self.books[0]),'output':entries[0]['output']})
  batch_jobs[0].event.emit({'t':'batch_item','index':0,'state':'done','output':entries[0]['output'],'bytes':100,'seconds':2.0,'pages':5})
  batch_jobs[0].event.emit({'t':'batch_item','index':1,'state':'skipped','message':'输出已存在，没有覆盖'})
  batch_jobs[0].event.emit({'t':'batch_done','ok':True,'cancelled':False,'done':1,'skipped':1,'failed':0})
  self.assertEqual([item.state for item in self.window._queue],[queue.DONE,queue.SKIPPED])
  self.assertFalse(manifest_path.exists())
  self.assertFalse(self.window._batch_worker_mode)

if __name__=='__main__':unittest.main()
