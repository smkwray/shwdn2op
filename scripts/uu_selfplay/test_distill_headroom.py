"""Resource accounting excludes observed low-priority work without hiding unknown CPU."""
from collections import namedtuple
import unittest
from unittest.mock import patch
import distill_headroom as d


class HeadroomTests(unittest.TestCase):
    def test_busy_host_with_low_priority_work_has_headroom(self):
        result = d.headroom({(1, 1): (19, 10)}, {(1, 1): (19, 16)}, 19, 1)
        self.assertEqual(result['normalPriorityCoresUpperBound'], 13)
        self.assertEqual(result['headroomCores'], 7)

    def test_unknown_and_reprioritized_work_remains_normal(self):
        result = d.headroom({(1, 1): (19, 10)}, {(1, 1): (0, 16), (2, 2): (19, 6)}, 18, 1)
        self.assertEqual(result['headroomCores'], 2)
        reused = d.headroom({(1, 1): (19, 10)}, {(1, 2): (19, 16)}, 18, 1)
        self.assertEqual(reused['headroomCores'], 2)

    def test_guest_and_iowait_not_double_counted(self):
        T = namedtuple('Times', 'user nice system idle iowait irq softirq steal guest guest_nice')
        self.assertEqual(d.busy_seconds(T(10, 4, 3, 20, 8, 1, 2, 0, 2, 1)), 20)

    def test_admission_boundary_memory_tts_and_core_count(self):
        import attempt
        with patch.object(d, 'processes', return_value={}), \
             patch.object(d, 'busy_seconds', side_effect=[0,17,0,17.01,0,17,0,17,0,17]), \
             patch.object(d.psutil, 'cpu_times'), patch.object(d.time, 'sleep'), \
             patch.object(d.time, 'monotonic', side_effect=[0,1]*5), \
             patch.object(d.psutil, 'cpu_count', side_effect=[20,20,20,20,16]), \
             patch.object(attempt, 'available_gib', side_effect=[40,40,39,40,40]), \
             patch.object(attempt, 'tts_busy', side_effect=[False,False,False,True,False]):
            r = {'ttsJobs': 'fixture', 'minimumAvailableGiB': 40}
            self.assertTrue(d.admission(r)['allowed'])
            for _ in range(4):
                self.assertFalse(d.admission(r)['allowed'])


if __name__ == '__main__':
    unittest.main()
