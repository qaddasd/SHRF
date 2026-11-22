import unittest

import torch

from shrf.scans import causal_prefix, coalesce_rows, exclusive_segmented_cumsum


def brute_force_exclusive_segmented_cumsum(values, group):
    """Independent O(T^2) FP64 oracle with an explicit reset per row."""
    if values.shape[0] == 0:
        return values.clone()
    rows = []
    for i in range(values.shape[0]):
        total = torch.zeros_like(values[i], dtype=torch.float64)
        for j in range(i):
            if group[j].item() == group[i].item():
                total = total + values[j].to(torch.float64)
        rows.append(total)
    return torch.stack(rows).to(values.dtype)


class ScanTest(unittest.TestCase):
    def assert_against_brute_force(self, values, group):
        actual = exclusive_segmented_cumsum(values, group)
        expected = brute_force_exclusive_segmented_cumsum(values, group)
        self.assertEqual(actual.shape, values.shape)
        self.assertEqual(actual.dtype, values.dtype)
        torch.testing.assert_close(actual, expected)

        weights = (torch.arange(values.numel(), device=values.device, dtype=values.dtype)
                   .reshape(values.shape) + 0.25)
        actual_grad = torch.autograd.grad((actual * weights).sum(), values)[0]
        if expected.requires_grad:
            expected_grad = torch.autograd.grad((expected * weights).sum(), values)[0]
        else:
            expected_grad = torch.zeros_like(values)
        torch.testing.assert_close(actual_grad, expected_grad)

    def assert_randomized_scan(self, device, cases):
        generator = torch.Generator(device=device).manual_seed(731)
        for case in range(cases):
            n = (case * 7) % 25
            group = torch.randint(0, 8, (n,), device=device, generator=generator).sort().values
            shape = (n,) if case % 3 == 0 else (n, 3)
            for dtype in (torch.float32, torch.float64):
                values = torch.randn(shape, device=device, dtype=dtype, generator=generator)
                values.requires_grad_()
                with self.subTest(case=case, dtype=dtype):
                    self.assert_against_brute_force(values, group)

    def test_empty_coalesced_input_keeps_shape_and_gradient(self):
        rows = torch.empty(0, 3, dtype=torch.float32, requires_grad=True)
        group = torch.empty(0, dtype=torch.long)
        groups, result = coalesce_rows(group, rows)
        self.assertEqual(groups.shape, (0,))
        self.assertEqual(result.shape, (0, 3))
        result.sum().backward()
        self.assertEqual(rows.grad.shape, rows.shape)

    def test_scan_against_brute_force(self):
        group = torch.tensor([1,1,1,3,3,4,4,4])
        x = torch.randn(8, 5).requires_grad_()
        actual = exclusive_segmented_cumsum(x, group)
        expected = torch.stack([x[(group == group[i]) & (torch.arange(8) < i)].sum(0) for i in range(8)])
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        torch.testing.assert_close(x.grad[:, 0], torch.tensor([2.,1.,0.,1.,0.,2.,1.,0.]))

    def test_adversarial_large_previous_segment_fp64(self):
        values = torch.tensor([[1e16], [1.], [1.], [1.]], dtype=torch.float64,
                              requires_grad=True)
        group = torch.tensor([0, 0, 1, 1])
        actual = exclusive_segmented_cumsum(values, group)
        expected = torch.tensor([[0.], [1e16], [0.], [1.]], dtype=torch.float64)
        torch.testing.assert_close(actual, expected)
        actual.backward(torch.tensor([[2.], [3.], [5.], [7.]], dtype=torch.float64))
        torch.testing.assert_close(values.grad, torch.tensor([[3.], [0.], [7.], [0.]],
                                                            dtype=torch.float64))

    def test_empty_repeated_singleton_and_sparse_groups(self):
        generator = torch.Generator().manual_seed(19)
        for group_values in ([], [4], [2, 2, 2, 2], [0, 1, 4, 8],
                             [0, 0, 3, 3, 3, 7, 11, 11]):
            group = torch.tensor(group_values, dtype=torch.long)
            values = torch.randn((len(group_values), 2), dtype=torch.float64,
                                 generator=generator).requires_grad_()
            with self.subTest(group=group_values):
                self.assert_against_brute_force(values, group)

    def test_randomized_scan_against_brute_force_and_gradients(self):
        self.assert_randomized_scan("cpu", 32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_adversarial_randomized_scan_and_gradients(self):
        values = torch.tensor([1e16, 1., 1., 1.], device="cuda", dtype=torch.float64,
                              requires_grad=True)
        group = torch.tensor([0, 0, 1, 1], device="cuda")
        actual = exclusive_segmented_cumsum(values, group)
        torch.testing.assert_close(actual, torch.tensor([0., 1e16, 0., 1.], device="cuda",
                                                       dtype=torch.float64))
        actual.sum().backward()
        torch.testing.assert_close(values.grad, torch.tensor([1., 0., 1., 0.], device="cuda",
                                                            dtype=torch.float64))
        self.assert_randomized_scan("cuda", 8)

    def test_distinct_read_write_groups(self):
        reads = torch.tensor([[[[2]], [[2]], [[0]], [[1]]]])
        writes = torch.tensor([[[[2]], [[0]], [[1]], [[1]]]])
        vals = torch.tensor([2.,3.,5.,7.]).reshape(1,4,1,1,1)
        actual = causal_prefix(reads, writes, vals).flatten()
        torch.testing.assert_close(actual, torch.tensor([0.,2.,3.,5.]))
