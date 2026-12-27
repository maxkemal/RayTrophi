"""Smoke test for the explicit, default-off predator/player setting."""

from rt_ipc import RtIpc


ipc = RtIpc()
before = ipc.call("fauna.animals.get")
assert before.get("attack_player") is False, before
try:
    enabled = ipc.call("fauna.animals.set", attack_player=True)
    assert enabled.get("attack_player") is True, enabled
    disabled = ipc.call("fauna.animals.set", attack_player=False)
    assert disabled.get("attack_player") is False, disabled
finally:
    ipc.call("fauna.animals.set", attack_player=before.get("attack_player", False))
print("PASS fauna.animals attack_player default-off toggle")
