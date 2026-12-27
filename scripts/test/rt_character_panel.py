"""P18. Run on a disposable character using the external Studio IPC client."""
import argparse
from rt_ipc import RtIpc

parser = argparse.ArgumentParser()
parser.add_argument("character")
args = parser.parse_args()
client = RtIpc()
for motion in ("walk", "lie"):
    reports = [client.call("rig.preview_motion", character=args.character, motion=motion,
                           mirror=mirror)["metrics"]["contacts"] for mirror in (False, True)]
    for side, other in (("left", "right"), ("right", "left")):
        for limb in ("front", "hind"):
            spans = reports[0][side + "_" + limb]
            assert spans == reports[1][other + "_" + limb]
            end = 0
            for a, b in spans:
                assert end <= a < b <= 1
                end = b
            if motion == "walk":
                assert spans
print("PASS normalized paw contacts and reflection")
