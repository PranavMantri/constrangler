import unittest,threading,time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import v3,v2
class Tests(unittest.TestCase):
    def test_resource_limits(self):
        self.assertEqual(v3.adjust(8,2,29,100),10)
        self.assertEqual(v3.adjust(14,2,29,100),16)
        self.assertEqual(v3.adjust(16,2,29,100),16)
        self.assertEqual(v3.adjust(16,13,29,100),12)
        self.assertEqual(v3.adjust(8,2,5,100),0)
        self.assertEqual(v3.adjust(0,2,25,100),8)
        self.assertEqual(v3.adjust(8,2,25,9),0)
    def test_rolling_and_no_duplicates(self):
        lock=threading.Lock(); running=0; peak=0; seen=[]; launched=threading.Event()
        def worker(block):
            nonlocal running,peak
            with lock:running+=1;peak=max(peak,running);seen.append(block[0]);
            if block[0]==8:launched.set()
            if block[0]==0:self.assertTrue(launched.wait(2),'wave barrier')
            else:time.sleep(.02)
            with lock:running-=1
        with patch.object(v2,'work',worker),ThreadPoolExecutor(max_workers=16) as pool:
            v3.schedule(pool,[[[i],[i+1]] for i in range(0,20,2)],lambda:False)
        self.assertEqual(sorted(seen),list(range(20)));self.assertLessEqual(peak,8)
    def test_stop(self):
        seen=[];stop=threading.Event()
        def worker(b):seen.append(b[0]);stop.set()
        with patch.object(v2,'work',worker),ThreadPoolExecutor(max_workers=16) as pool:
            v3.schedule(pool,[[[i],[i+1]] for i in range(0,40,2)],stop.is_set)
        self.assertLessEqual(len(seen),8)
    def test_worker_error_propagates(self):
        def worker(b):raise RuntimeError('fixture failure')
        with patch.object(v2,'work',worker),ThreadPoolExecutor(max_workers=16) as pool:
            with self.assertRaisesRegex(RuntimeError,'fixture failure'):
                v3.schedule(pool,[[[0],[1]]],lambda:False)
if __name__=='__main__':unittest.main(verbosity=2)
