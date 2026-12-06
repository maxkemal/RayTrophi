import unittest

import numpy as np

from tools.perception_bridge.multi_card_publisher import (
    CardBatch,
    ENTRY,
    HEADER,
    MAGIC,
    MAX_CARDS,
    MAX_SIDE,
    TABLE_SIZE,
    pack_shared_batch,
)
from tools.perception_bridge.multisensor.protocol import CardFrame


def _frame(width, height, value, x=1.25):
    return CardFrame(1, x, -2.5, 1.7, np.full((height, width, 4), value, dtype=np.uint8))


class MultiCardPublisherProtocolTests(unittest.TestCase):
    def test_pack_table_offsets_and_empty_batch(self):
        table, payload = pack_shared_batch(CardBatch(
            42, ((7, _frame(2, 1, 10)), (9, _frame(1, 2, 20))))
        )
        self.assertEqual(len(table), TABLE_SIZE)
        self.assertEqual(len(payload), 16)
        first = ENTRY.unpack_from(table, 0)
        second = ENTRY.unpack_from(table, ENTRY.size)
        self.assertEqual(first[:3], (7, 2, 1))
        self.assertEqual(first[6:], (0, 8))
        self.assertEqual(second[:3], (9, 1, 2))
        self.assertEqual(second[6:], (8, 8))
        self.assertEqual(payload, bytes([10]) * 8 + bytes([20]) * 8)
        empty_table, empty_payload = pack_shared_batch(CardBatch(43, ()))
        self.assertEqual(empty_table, bytes(TABLE_SIZE))
        self.assertEqual(empty_payload, b"")

    def test_rejects_invalid_batch_before_encoding(self):
        cases = (
            ((1, _frame(1, 1, 1)), (1, _frame(1, 1, 2))),
            ((-1, _frame(1, 1, 1)),),
            ((1, _frame(MAX_SIDE + 1, 1, 1)),),
            tuple((i, _frame(1, 1, i)) for i in range(MAX_CARDS + 1)),
        )
        for entries in cases:
            with self.subTest(count=len(entries)):
                with self.assertRaises(ValueError):
                    pack_shared_batch(CardBatch(1, entries))

    def test_format_constants_are_stable(self):
        self.assertEqual(HEADER.format, "<QQII")
        self.assertEqual(ENTRY.format, "<IHHfffII")
        self.assertEqual(MAGIC, 0x32435652)
        self.assertEqual(ENTRY.size, 28)


if __name__ == "__main__":
    unittest.main()
