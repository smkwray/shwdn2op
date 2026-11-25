"""uu_terminal_cf_teacher_v1 actor residual: shape contract, hook algebra, fit direction. Run on a torch host."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

import actor_residual as ar


class Dist:
    temperature = 1.

    def __call__(self, logits):
        return SimpleNamespace(probs=torch.softmax(logits, -1))


def params(seed=0, scale=.1):
    g = torch.Generator().manual_seed(seed)
    return {"U": torch.randn(13, 4, generator=g) * scale, "V": torch.randn(4, 500, generator=g) * scale,
            "b": torch.randn(13, generator=g) * scale}


class ResidualTest(unittest.TestCase):
    def test_parameter_count_and_actor_contract(self):
        self.assertEqual(ar.PARAMETERS, 2065)
        self.assertEqual(ar.check_actor(SimpleNamespace(out=torch.nn.Linear(500, 91))), 7)
        with self.assertRaises(ValueError):ar.check_actor(SimpleNamespace(out=torch.nn.Linear(400, 91)))
        with self.assertRaises(ValueError):ar.check_actor(SimpleNamespace(out=torch.nn.Linear(500, 90)))

    def test_file_is_hash_bound_and_shape_checked(self):
        with tempfile.TemporaryDirectory() as d:
            p = params()
            digest = ar.save(Path(d) / "r.json", p["U"], p["V"], p["b"], {"note": "test"})
            loaded = ar.load(Path(d) / "r.json", digest)
            self.assertTrue(torch.equal(loaded["V"], p["V"].float()))
            with self.assertRaises(ValueError):ar.load(Path(d) / "r.json", "0" * 64)
            with self.assertRaises(ValueError):ar.save(Path(d) / "bad.json", p["U"][:, :3], p["V"], p["b"], {})
            raw = json.loads((Path(d) / "r.json").read_text()); raw["b"] = [float("nan")] * 13
            (Path(d) / "nan.json").write_text(json.dumps(raw))
            import hashlib
            with self.assertRaises(ValueError):ar.load(Path(d) / "nan.json", hashlib.sha256((Path(d) / "nan.json").read_bytes()).hexdigest())

    def test_same_change_on_every_gamma_and_illegal_stays_illegal(self):
        # Seeded inputs; float64 logits so out - z recovers the residual exactly (in float32, (z + d) - z loses the low
        # bits of a near-zero d and allclose failed on ~8% of unseeded draws). adjust_logits casts d to the logits dtype.
        p, g = params(), torch.Generator().manual_seed(7)
        h = torch.randn(2, 1, 500, generator=g)
        z = torch.randn(2, 1, 7, 13, generator=g, dtype=torch.float64); z[..., 3] = float("-inf")
        out = ar.adjust_logits(z, h, p)
        self.assertTrue(torch.isinf(out[..., 3]).all())
        d = out - z; d[..., 3] = 0
        self.assertTrue(torch.allclose(d[:, :, 0], d[:, :, 6]))
        self.assertTrue(torch.allclose(d[0, 0, 0, :3], (h[0, 0] @ p["V"].T @ p["U"].T + p["b"])[:3].double()))
        zero = {k: torch.zeros_like(v) for k, v in p.items()}
        self.assertTrue(torch.equal(ar.adjust_logits(z, h, zero), z))

    def test_only_residual_rows_change(self):
        dist, p = Dist(), params()
        z, h = torch.randn(3, 1, 7, 13), torch.randn(3, 1, 500)
        base = dist(z).probs
        got = ar.residual_probabilities(dist, z, h, [None, p, None], base)
        self.assertTrue(torch.equal(got[0], base[0]) and torch.equal(got[2], base[2]))
        self.assertTrue(torch.allclose(got[1:2], dist(ar.adjust_logits(z[1:2], h[1:2], p)).probs))
        dist.temperature = .5
        with self.assertRaises(ValueError):ar.residual_probabilities(dist, z, h, [p, None, None], base)

    def test_fit_moves_labelled_rows_toward_targets_and_stays_near_e34_elsewhere(self):
        g = torch.Generator().manual_seed(1)
        direction = torch.randn(500, generator=g); direction /= direction.norm()
        H = torch.randn(400, 500, generator=g) * .3
        H[:40] += 3 * direction  # labelled roots share a feature direction
        Z = torch.randn(400, 13, generator=g); Z[:, 12] = float("-inf")
        labelled = [(r, [0, 5, 7], [0., 1., 0.]) for r in range(40)]
        hp = {"lr": .02, "steps": 300, "kl": 1., "l2": 1e-4, "initScale": .01}
        U, V, b, history = ar.fit(H, Z, labelled, hp, seed=3)
        p = {"U": U, "V": V, "b": b}
        z1 = Z + ar.delta(H, p)
        before = torch.softmax(Z[:40][:, [0, 5, 7]], -1)[:, 1].mean()
        after = torch.softmax(z1[:40][:, [0, 5, 7]], -1)[:, 1].mean()
        self.assertGreater(float(after), float(before) + .2)
        self.assertTrue(torch.isinf(z1[:, 12]).all())
        p0, p1 = torch.softmax(Z[40:], -1), torch.softmax(z1[40:], -1)
        kl = (p0 * (p0.clamp_min(1e-12).log() - p1.clamp_min(1e-12).log())).sum(-1).mean()
        self.assertLess(float(kl), .1)
        self.assertLess(history[-1]["loss"], history[0]["loss"])


if __name__ == "__main__":
    unittest.main()
