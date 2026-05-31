import tempfile
import unittest

import mlx.core as mx
import numpy as np

import prepare


class ZeroLogitModel:
    def __call__(self, inputs):
        return mx.zeros(inputs.shape)


class PrepareTests(unittest.TestCase):
    def test_block_is_stable(self):
        board = np.zeros((6, 6), dtype=np.uint8)
        board[2:4, 2:4] = 1
        self.assertTrue(np.array_equal(prepare.game_of_life_step(board), board))

    def test_blinker_has_period_two(self):
        board = np.zeros((7, 7), dtype=np.uint8)
        board[3, 2:5] = 1
        self.assertTrue(np.array_equal(prepare.game_of_life_step(prepare.game_of_life_step(board)), board))

    def test_small_generation_loader_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prepare.generate_dataset(cache_dir=tmpdir, small=True, overwrite=True)

            train = prepare.load_split("train", cache_dir=tmpdir, small=True)
            self.assertEqual(train.shape, (16, 8, 32, 32))
            self.assertEqual(set(np.unique(np.asarray(train)).tolist()), {0, 1})

            loader = prepare.make_dataloader(
                "train",
                batch_size=4,
                seq_len=64,
                cache_dir=tmpdir,
                small=True,
                seed=7,
            )
            inputs, targets, _ = next(loader)
            self.assertTrue(np.array_equal(np.asarray(inputs[:, 1:]), np.asarray(targets[:, :-1])))

            metrics = prepare.evaluate_bpc(
                ZeroLogitModel(),
                batch_size=4,
                seq_len=64,
                split="val",
                eval_tokens=4096,
                cache_dir=tmpdir,
                small=True,
            )
            self.assertAlmostEqual(metrics["bpc"], 1.0, places=5)

            self.assertEqual(
                prepare.one_step_oracle_accuracy("val", cache_dir=tmpdir, small=True, max_pairs=16),
                1.0,
            )

    def test_seed_ranges_are_disjoint(self):
        specs = prepare.split_specs(prepare.build_config(small=False))
        ranges = {
            name: set(range(spec.seed_start, spec.seed_start + spec.count))
            for name, spec in specs.items()
        }
        self.assertTrue(ranges["train"].isdisjoint(ranges["val"]))
        self.assertTrue(ranges["train"].isdisjoint(ranges["hard_val"]))
        self.assertTrue(ranges["val"].isdisjoint(ranges["hard_val"]))


if __name__ == "__main__":
    unittest.main()

