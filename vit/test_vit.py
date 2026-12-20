"""CPU checks. Run from the vit directory with python -m unittest -v."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image

from analyze import REF, early, exact, holm, load, rows, summary
from classify import classifier, epoch, transforms
from prepare import target
from pretrain import Align, alignment


class AnalysisTests(unittest.TestCase):
    def test_metrics(self):
        self.assertAlmostEqual(early(dict(enumerate(range(1, 11), 1))), 5.5)
        self.assertEqual(exact([1.] * 10), 2 / 1024)
        self.assertEqual(exact([0.] * 10), 1.)
        self.assertEqual(holm([.2, .01, .03]), [.2, .03, .06])
        for invalid in [[], list(rows(None))[:-1], list(rows(None))*2]:
            with self.assertRaises(ValueError):
                load(invalid)

    def test_reference(self):
        with (REF / "table1.csv").open() as f:
            expected = list(csv.reader(f))[1:]
        output = list(summary(load(rows(None))))
        self.assertEqual(len(output), 6)
        self.assertEqual(len(expected), 6)
        for a, b in zip(output, expected):
            self.assertEqual(a[:2], b[:2])
            np.testing.assert_allclose(a[2:], np.array(b[2:], dtype=float), atol=1e-9)


class ModelTests(unittest.TestCase):
    def test_pairs(self):
        # Reordered batch, arbitrary diagonal and a known off-diagonal residual.
        z = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
        rdm = torch.tensor([[4., 1., 0.], [1., 4., .5], [0., .5, 4.]])
        loss = alignment(z, torch.tensor([2, 0, 1]), rdm)
        self.assertAlmostEqual(loss.item(), .25 / 3)

    def test_inputs(self):
        for ds in ("cifar10", "mnist", "imagenet100"):
            for train in (True, False):
                im = Image.new("L" if ds == "mnist" else "RGB", (32, 32))
                self.assertEqual(transforms(ds, train)(im).shape, (3, 224, 224))

    def test_transfer(self):
        torch.manual_seed(1)
        model = Align(target(REF / "target_rdm.npy"))
        x = torch.randn(3, 3, 224, 224)
        z = model(x)
        self.assertEqual(z.shape, (3, 2304))
        loss = alignment(z, torch.tensor([1, 5, 2]), model.rdm)
        loss.backward()
        grad = model.net.blocks[0].attn.qkv.weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
        self.assertIsNone(model.net.blocks[3].attn.qkv.weight.grad)
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "mock.pt"
            torch.save({"model": model.net.state_dict(), "seed": 1, "epochs": 300}, ck)
            torch.manual_seed(1)
            head = classifier(10, 1).head.weight.detach().clone()
            torch.manual_seed(1)
            net = classifier(10, 1, ck)
            torch.testing.assert_close(net.head.weight, head)
            torch.testing.assert_close(net.cls_token, model.net.cls_token)
            del model, loss, z
            opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
            data = [(x, torch.tensor([1, 2, 0]))]
            for optimizer in (opt, None):
                scores = epoch(net, data, torch.device("cpu"), optimizer)
                self.assertTrue(np.isfinite(scores).all())
            self.assertFalse(torch.equal(head, net.head.weight))


if __name__ == "__main__":
    unittest.main()
