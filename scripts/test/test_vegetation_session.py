"""Offline checks for the live test preflight."""
import unittest
from unittest.mock import Mock

from vegetation_session_guard import require_clean_draft
from rt_ipc import RtIpcError


class DraftGuard(unittest.TestCase):
    clean = dict(species="English Oak", parameters={}, undo_count=0, redo_count=0,
                 busy=False, focused=False)

    def test_empty(self):
        require_clean_draft(Mock(return_value=self.clean))
        require_clean_draft(Mock(side_effect=RtIpcError("Use action=open to start Vegetation Studio.")))

    def test_refuses_other_states_without_opening_panel(self):
        for change in (dict(parameters={"branchSplines": [{"id": 1}]}), dict(undo_count=1),
                       dict(redo_count=1), dict(focused=True), dict(busy=True),
                       dict(species="Scots Pine"), dict(parameters=None)):
            with self.subTest(change=change):
                q = Mock(return_value=dict(self.clean, **change))
                with self.assertRaises(RuntimeError):
                    require_clean_draft(q)
                q.assert_called_once_with("vegetation.draft")

    def test_disposable_snapshot_must_match(self):
        draft = dict(self.clean, parameters={"seed": 43}, revision=49)
        require_clean_draft(Mock(return_value=draft), disposable_snapshot=draft.copy())
        for change in (dict(revision=50), dict(parameters={"seed": 44}), dict(busy=True)):
            with self.assertRaises(RuntimeError):
                require_clean_draft(Mock(return_value=dict(draft, **change)),
                                    disposable_snapshot=draft)

    def test_ipc_failure_stops_test(self):
        with self.assertRaises(RtIpcError):
            require_clean_draft(Mock(side_effect=RtIpcError("pipe closed")))


if __name__ == "__main__":
    unittest.main()
