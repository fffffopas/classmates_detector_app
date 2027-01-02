import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from label_dataset import create_app


class LabelTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "dataset"
        for name in ("А", "Б"):
            (self.root / "ai-dataset" / name).mkdir(parents=True)
        (self.root / "ai-dataset/А/group.jpg").write_bytes(b"photo")
        folder = self.root / "ready_dataset/А"
        folder.mkdir(parents=True)
        for i in range(1, 4):
            (folder / f"group.jpg__{i:03}.png").write_bytes(bytes([i]))
        self.client = TestClient(create_app(self.root), base_url="http://127.0.0.1:8000",
                                 headers={"X-Labeler": "1"})
        state = self.client.get("/api/list").json()
        self.assertEqual(state["names"], ["А", "Б"])
        self.assertEqual(state["labels"], {})
        self.keys = [i["key"] for i in state["items"]]

    def edit(self, revision, keys, label):
        return self.client.post("/api/edit", json=dict(revision=revision, keys=keys, label=label))

    def test_explicit_labels_only(self):
        self.assertEqual(self.client.get("/api/image", params={
            "key": self.keys[0], "full": True}).content, b"photo")
        self.edit(0, self.keys[:1], "Б").raise_for_status()
        self.edit(1, self.keys[1:2], "@unknown").raise_for_status()
        response = self.client.post("/api/export", json={"revision": 2})
        dest = self.root.parent / response.json()["path"]
        self.assertEqual((dest / "labeled_dataset/Б/000001.png").read_bytes(), b"\x01")
        self.assertEqual((dest / "labeled_dataset/Неизвестный/000002.png").read_bytes(), b"\x02")
        self.assertEqual(len(list(dest.rglob("*.png"))), 2)
        self.assertEqual(len(list((self.root / "ready_dataset").rglob("*.png"))), 3)

    def test_undo_batch_and_reject_stale_changes(self):
        self.edit(0, self.keys[:1], "@reject").raise_for_status()
        self.edit(1, self.keys, "Б").raise_for_status()
        self.assertEqual(self.edit(1, self.keys, "А").status_code, 409)
        restored = self.client.post("/api/undo", json={"revision": 2}).json()
        self.assertEqual(restored["labels"], {self.keys[0]: "@reject"})
        self.assertEqual(self.edit(3, self.keys, "../bad").status_code, 400)
        self.assertEqual(self.edit(3, ["../bad"], "Б").status_code, 400)


if __name__ == "__main__":
    unittest.main()
