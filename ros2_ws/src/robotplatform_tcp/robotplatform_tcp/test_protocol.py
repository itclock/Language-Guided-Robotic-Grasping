import json
import struct
import unittest

from .protocol import decode_payload_json, encode_request


class ProtocolTests(unittest.TestCase):
    def test_request_frame_and_payload(self):
        frame = encode_request('system/ping', {'text': '中文'}, 7)
        self.assertEqual(struct.unpack('!I', frame[:4])[0], len(frame) - 4)
        envelope = json.loads(frame[4:].decode('utf-8'))
        self.assertEqual(envelope['request_id'], 7)
        self.assertEqual(json.loads(envelope['payload_json'])['text'], '中文')

    def test_invalid_payload_is_preserved(self):
        self.assertEqual(
            decode_payload_json({'payload_json': 'not-json'}),
            {'raw_payload_json': 'not-json'},
        )


if __name__ == '__main__':
    unittest.main()
