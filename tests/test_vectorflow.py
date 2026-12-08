import array
import unittest

import vectorflow


class TestMatrixOps(unittest.TestCase):
    def test_add_subtract_transpose(self):
        self.assertIsInstance(vectorflow.has_cuda(), bool)
        a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        b = [[6.0, 5.0, 4.0], [3.0, 2.0, 1.0]]

        added = vectorflow.add(a, b)
        self.assertEqual(added, [[7.0, 7.0, 7.0], [7.0, 7.0, 7.0]])

        sub = vectorflow.subtract(a, b)
        self.assertEqual(sub, [[-5.0, -3.0, -1.0], [1.0, 3.0, 5.0]])

        t = vectorflow.transpose(a)
        self.assertEqual(t, [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])

    def test_rectangular_multiply(self):
        a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        b = [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]
        prod = vectorflow.multiply(a, b)
        self.assertEqual(prod, [[58.0, 64.0], [139.0, 154.0]])

    def test_buffer_protocol_2d(self):
        buf_a = memoryview(array.array("f", [1.0, 2.0, 3.0, 4.0])).cast("B").cast("f", shape=(2, 2))
        buf_b = memoryview(array.array("f", [5.0, 6.0, 7.0, 8.0])).cast("B").cast("f", shape=(2, 2))
        prod = vectorflow.multiply(buf_a, buf_b)
        self.assertEqual(prod, [[19.0, 22.0], [43.0, 50.0]])

    def test_invalid_inputs_raise_value_or_type_error(self):
        with self.assertRaises(ValueError):
            vectorflow.add([[1.0, 2.0]], [[1.0]])
        with self.assertRaises(ValueError):
            vectorflow.multiply([[1.0, 2.0]], [[1.0, 2.0]])
        with self.assertRaises(ValueError):
            vectorflow.transpose([])
        with self.assertRaises(ValueError):
            vectorflow.add([[1.0, 2.0], [3.0]], [[1.0, 2.0], [3.0, 4.0]])
        with self.assertRaises(TypeError):
            vectorflow.transpose("abc")


class TestModel(unittest.TestCase):
    def test_xor_convergence(self):
        x = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
        y = [[0.0], [1.0], [1.0], [0.0]]

        model = vectorflow.Model([2, 6, 1], activation="sigmoid", seed=42)
        self.assertEqual(model.layers, [2, 6, 1])
        self.assertEqual(model.activation, "sigmoid")

        losses = model.train(x, y, epochs=2500, learning_rate=0.5)
        self.assertEqual(len(losses), 2500)
        self.assertLess(losses[-1], 0.02)
        self.assertLess(losses[-1], losses[0])

        preds = model.predict(x)
        self.assertEqual(len(preds), 4)
        self.assertLess(preds[0][0], 0.2)
        self.assertGreater(preds[1][0], 0.8)
        self.assertGreater(preds[2][0], 0.8)
        self.assertLess(preds[3][0], 0.2)

        single = model.predict([0.0, 1.0])
        self.assertEqual(len(single), 1)
        self.assertGreater(single[0], 0.8)

    def test_activations_and_validation(self):
        for act in ("relu", "leaky_relu", "linear"):
            m = vectorflow.Model([2, 4, 1], activation=act, use_cuda=False, seed=7)
            self.assertEqual(m.activation, act)
            self.assertFalse(m.use_cuda)
            out = m.predict([[1.0, -2.0]])
            self.assertEqual(len(out), 1)
            self.assertEqual(len(out[0]), 1)

        with self.assertRaises(ValueError):
            vectorflow.Model([2])
        with self.assertRaises(ValueError):
            vectorflow.Model([2, 0, 1])
        with self.assertRaises(ValueError):
            vectorflow.Model([2, 3, 1], activation="unknown")


if __name__ == "__main__":
    unittest.main()
