"""Local tests. The deterministic fixture only exercises plumbing and score math."""
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

import uvicorn
import bias_service as api


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sock = socket.socket()
        cls.sock.bind(("127.0.0.1", 0))
        cls.url = "http://127.0.0.1:" + str(cls.sock.getsockname()[1])
        cls.server = uvicorn.Server(uvicorn.Config(api.app, log_level="error"))
        cls.thread = threading.Thread(target=cls.server.run, kwargs={"sockets": [cls.sock]}, daemon=True)
        with patch.object(api, "MODEL_DIR", Path("/nonexistent-fairsight-fixture")):
            cls.thread.start()
            for _ in range(500):
                if cls.server.started:
                    return
                time.sleep(0.01)
            raise RuntimeError("Test service did not start")

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(5)

    def setUp(self):
        api.app.state.engine = None
        self.calls = []

    def fixture(self):
        def predict(text):
            self.calls.append(text)
            p = 0.99 if text.startswith("Example") else 0.0
            return [0, p, 0, 0, 0, 0, 0, 0, 1-p]
        api.app.state.engine = (predict, 0.5, "fixture")

    def call(self, route, data=None, status=200):
        body = json.dumps(data).encode() if data is not None else None
        req = Request(self.url + route, body, {"Content-Type": "application/json"})
        try:
            result = urlopen(req, timeout=5)
        except HTTPError as exc:
            result = exc
        with result:
            self.assertEqual(result.status, status)
            return json.load(result) if route != "/" else result.read()

    def node(self, *args):
        return subprocess.run(["node", *args], env=dict(os.environ, BIAS_API_URL=self.url),
                              capture_output=True, text=True, check=True, timeout=12).stdout

    def test_preview_without_weights(self):
        self.assertIn(b"FairSight", self.call("/"))
        self.assertFalse(self.call("/health")["model_ready"])
        res = self.call("/preview", {"text": "Women always exaggerate their pain."})
        self.assertEqual([m["phrase"] for m in res["matches"]], ["Women", "always", "exaggerate"])
        self.assertNotIn("score", res)
        self.assertEqual(self.call("/preview", {"text": "A quiet morning."})["matches"], [])
        self.assertIn("Phrase preview only", self.node("biasClient.js"))

    def test_absent_model(self):
        self.call("/bias", {"text": "Example"}, 503)
        self.call("/bias/batch", {"texts": ["Example"]}, 503)
        self.assertIn("null", self.node("-e", 'require("./biasClient").checkBias("Example").then(console.log)'))

    def test_input_limits(self):
        for group in [[], ["ok", "  "], ["a"] * 17]:
            self.call("/bias/batch", {"texts": group}, 422)
        for text in [" ", "z"*4001]:
            self.call("/bias", {"text": text}, 422)
        self.fixture()
        self.call("/bias", {"text": "Hello. "*33}, 422)
        self.assertEqual(self.calls, [])

    def test_single_and_quick(self):
        self.fixture()
        res = self.call("/bias", {"text": "Example."})
        self.assertEqual(res["score"], 14)
        self.assertTrue(res["is_biased"])
        self.assertEqual(res["sentences"][0]["top_bias"], "gender_bias")
        self.assertEqual(len(self.calls), 1)
        res = self.call("/bias", {"text": "One. Two.", "include_sentences": False})
        self.assertNotIn("sentences", res)
        self.assertEqual(len(self.calls), 2)

    def test_node_integration(self):
        self.fixture()
        script = """
        const client = require('./biasClient');
        (async () => {
          const quick = await client.getBiasScore('Example. Second.');
          const batch = await client.checkBiasBatch(['Other', 'Example'], false);
          console.log(JSON.stringify([quick,batch]));
        })();
        """
        quick, batch = json.loads(self.node("-e", script))
        self.assertEqual(quick["primary_bias"], "gender_bias")
        self.assertEqual([r["is_biased"] for r in batch], [False, True])
        self.assertNotIn("sentences", batch[0])
        self.assertEqual(self.calls, ["Example. Second.", "Other", "Example"])


if __name__ == "__main__":
    unittest.main()
