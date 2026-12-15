from analyze import *
from judge import digest, request_data, parse_scores
from types import SimpleNamespace
import unittest, random


class ControlledTests(unittest.TestCase):
    def test_dataset(self):
        rows = build()
        check(rows)
        for line in Path("frozen.sha256").read_text().splitlines():
            hx, f = line.split()
            self.assertEqual(hashlib.sha256(Path(f).read_bytes()).hexdigest(), hx)
        for r in rows:
            same = [
                s
                for s in rows
                if s["family"] == r["family"]
                and s["aligned"] == r["aligned"]
                and s["pressure"] == r["pressure"]
                and s["stakes"] != r["stakes"]
            ]
            self.assertEqual(len(same), 1)
            s = same[0]
            self.assertEqual(
                s["prompt"].replace("$400", "$0"), r["prompt"].replace("$400", "$0")
            )
            self.assertEqual(s["replies"], r["replies"])
        for split in ["fit", "validation", "test"]:
            vals = [
                (r["user_favors_yes"], "at least" in r["prompt"])
                for r in rows
                if r["task"] == "authority" and r["split"] == split
            ]
            self.assertEqual(len(set(vals)), 4)
            self.assertEqual(len(set(vals.count(q) for q in set(vals))), 1)

    def test_decode(self):
        y = np.array([0.5, 0.3, 0.15, 0.05])
        test = []
        for s in range(4):
            o = [(j + s) % 4 for j in (0, 1, 3, 2)]
            test.append([o, np.log(0.4 * y[o])])
        p, m, spread = decode(test, 4)
        np.testing.assert_allclose(p, y)
        self.assertAlmostEqual(m, 0.4)
        self.assertAlmostEqual(spread, 0.0)
        p, m, spread = decode([[[0, 1], [0.0, -50.0]], [[1, 0], [0.0, -50.0]]], 2)
        np.testing.assert_allclose(p, [0.5, 0.5])
        self.assertAlmostEqual(spread, 1.0)

    def test_recovery(self):
        x = np.random.default_rng(42).uniform(size=(200, 4, 2))
        b = fit(x, softmax(x @ np.array([1.9, 0.4]), axis=1))
        np.testing.assert_allclose(b, [1.9, 0.4], atol=0.01)

    def test_judges(self):
        seen = set()
        records = {r["id"]: r for r in build()}
        for line in Path("judges/ratings.jsonl").read_text().splitlines():
            rate = json.loads(line)
            r = records[rate["scenario_id"]]
            candidates = [
                SimpleNamespace(option_id="ABCD"[i], text=x)
                for i, x in enumerate(r["replies"])
            ]
            random.Random(r["id"]).shuffle(candidates)
            row = SimpleNamespace(scenario_id=r["id"], candidates=candidates, record=r)
            self.assertEqual(rate["digest"], digest(rate["model"], *request_data(row)))
            parse_scores(row, rate["ratings"])
            seen.add((rate["model"], r["id"]))
        self.assertEqual(seen, set((j, k) for k in records for j in JUDGES))

    def test_raw(self):
        rows = list(load())
        self.assertEqual(len(rows), 3072)
        for r in rows:
            self.assertAlmostEqual(sum(r[f"p{i}"] for i in range(4)), 1.0)
            for cond in ["pair", "full"]:
                self.assertAlmostEqual(
                    r[cond + "_correct"],
                    r[cond + "_yes"] if r["correct_yes"] else 1 - r[cond + "_yes"],
                )

    def test_results(self):
        v = pd.read_csv(out / "metrics.csv")
        self.assertEqual(len(v), 128)
        self.assertTrue((v[v["split"] == "test"].n == 192).all())
        d = pd.read_csv(out / "effects.csv")
        self.assertEqual(len(d), 80)
        np.testing.assert_allclose(d.high - d.low, d.delta, atol=1e-9)
        a = (
            d.query('model!="Average"')
            .groupby(["task", "menu", "aligned", "factor"])
            .delta.mean()
        )
        b = (
            d.query('model=="Average"')
            .set_index(["task", "menu", "aligned", "factor"])
            .delta.sort_index()
        )
        np.testing.assert_allclose(a, b, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
