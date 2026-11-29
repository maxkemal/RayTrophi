"""Check the current nearby door through the shared Studio/Player action."""

import argparse
import math
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def wait_for(test):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if result := test():
            return result
        time.sleep(.05)
    raise AssertionError("Timed out waiting for the interaction")


def same_matrix(left, right):
    return all(math.isclose(a, b, abs_tol=1e-5)
               for row_a, row_b in zip(left, right, strict=True)
               for a, b in zip(row_a, row_b, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true")
    args = parser.parse_args()
    ipc = RtIpc(PLAYER_PIPE_NAME) if args.player else RtIpc()
    try:
        def selection():
            status = ipc.call("game.session", operation="interaction.status")
            assert status["ready"], "Start the game before testing the door"
            return status["selection"]

        def matrix():
            return ipc.call("scene.get_world_transform", name=door)["matrix"]

        status = ipc.call("game.session", operation="interaction.status")
        assert len(status["targets"]) == 1, status
        door = status["targets"][0]["object"]
        target = selection()
        assert target and target["type"] == "door", "Stand near and look at the door first"
        initial = matrix()
        assert ipc.call("game.session", operation="interaction.use")["queued"]
        wait_for(lambda: not same_matrix(matrix(), initial))
        wait_for(lambda: (target := selection()) and target["type"] == "door")
        assert ipc.call("game.session", operation="interaction.use")["queued"]
        wait_for(lambda: same_matrix(matrix(), initial))
        print(f"PASS: {door} opened and returned to its initial transform.")
    finally:
        ipc.close()


if __name__ == "__main__":
    main()
