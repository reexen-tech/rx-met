"""Static matrix normalization preserves floating semantics and trainability."""
import copy
import json
import tempfile
import unittest

import torch
from torch import nn

from aimet_torch.model_preparer import prepare_model
from aimet_torch.static_matmul import normalize_static_matmuls


class MatrixModel(nn.Module):
    def __init__(self, shape, left=True, trainable=False):
        super().__init__()
        value = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(shape) / 19
        if trainable:
            self.matrix = nn.Parameter(value)
        else:
            self.register_buffer("matrix", value)
        self.left = left

    def forward(self, x):
        return self.matrix @ x if self.left else x @ self.matrix


class StaticMatmulTest(unittest.TestCase):
    def normalized(self, model):
        prepared = prepare_model(model)
        converted = copy.deepcopy(prepared)
        records = normalize_static_matmuls(converted)
        self.assertEqual(len(records), 1)
        return prepared, converted, converted.get_submodule(records[0]["module_name"])

    def test_left_and_right_preserve_matrix_vector_and_broadcast_shapes(self):
        for left in (False, True):
            matrix = (3, 4) if left else (4, 3)
            for prefix in ((), (1,), (1, 1)):
                for batch in (None, (), (2,), (2, 5)):
                    shape = (4,) if batch is None else (*batch, *((4, 6) if left else (6, 4)))
                    with self.subTest(left=left, constant_shape=prefix + matrix, activation=shape):
                        model = MatrixModel(prefix + matrix, left)
                        original_state = copy.deepcopy(model.state_dict())
                        x = torch.randn(shape)
                        prepared, converted, linear = self.normalized(model)
                        torch.testing.assert_close(converted(x), model(x))
                        torch.testing.assert_close(prepared(x), model(x))
                        self.assertFalse(linear.weight.requires_grad)
                        self.assertEqual(linear.weight.shape, (3, 4))
                        for name, value in model.state_dict().items():
                            torch.testing.assert_close(value, original_state[name], atol=0, rtol=0)

    def test_trainable_weight_and_activation_gradients_preserved(self):
        for left in (False, True):
            with self.subTest(left=left):
                model = MatrixModel((3, 4) if left else (4, 3), left, trainable=True)
                _, converted, linear = self.normalized(model)
                x = torch.randn((2, 4, 6) if left else (2, 6, 4), requires_grad=True)
                other = x.detach().clone().requires_grad_()
                model(x).square().mean().backward()
                converted(other).square().mean().backward()
                torch.testing.assert_close(other.grad, x.grad)
                expected = model.matrix.grad if left else model.matrix.grad.T
                torch.testing.assert_close(linear.weight.grad, expected)
                self.assertTrue(linear.weight.requires_grad)

    def test_static_transpose_view_preserves_gradient(self):
        class View(nn.Module):
            def __init__(self):
                super().__init__()
                self.matrix = nn.Parameter(torch.randn(4, 3))
            def forward(self, x):
                return self.matrix.T @ x
        model = View()
        _, converted, linear = self.normalized(model)
        x = torch.randn(4, 5)
        model(x).sum().backward()
        converted(x).sum().backward()
        torch.testing.assert_close(linear.weight.grad, model.matrix.grad.T)

    def test_no_extra_random_initialization(self):
        model = prepare_model(MatrixModel((3, 4)))
        state = torch.get_rng_state().clone()
        normalize_static_matmuls(model)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_dynamic_matmul_is_unchanged(self):
        class Dynamic(nn.Module):
            def forward(self, x, y):
                return x @ y
        model = prepare_model(Dynamic())
        before = model.code
        self.assertEqual(normalize_static_matmuls(model), [])
        self.assertEqual(model.code, before)

    def test_quantsim_records_source_mapping_and_keeps_original_model(self):
        from aimet_common.run_context import execution
        from aimet_torch.v2.quantsim import QuantizationSimModel
        from tests.support.torch_export import CONFIG
        model = prepare_model(MatrixModel((3, 4)))
        original_code = model.code
        with tempfile.TemporaryDirectory() as root, execution(root, 'static_matmul_test') as run:
            sim = QuantizationSimModel(model, torch.randn(4, 2), quant_scheme='tf',
                                       config_file=str(CONFIG))
            record = json.loads((run.root / 'config/static_matmul.json').read_text())
            self.assertEqual(record['operators'][0]['source_name'], 'matrix')
            self.assertEqual(record['operators'][0]['constant_operand'], 0)
            self.assertEqual(model.code, original_code)
            self.assertTrue(hasattr(model, 'matrix'))
            self.assertFalse(hasattr(sim.model, 'matrix'))

    def test_batched_non_singleton_weight_fails_before_rewriting(self):
        model = prepare_model(MatrixModel((2, 3, 4)))
        before = model.code
        with self.assertRaisesRegex(ValueError, 'unsupported shape'):
            normalize_static_matmuls(model)
        self.assertEqual(model.code, before)

    def test_shared_trainable_weight_is_not_silently_cloned(self):
        class Shared(nn.Module):
            def __init__(self):
                super().__init__()
                self.matrix = nn.Parameter(torch.randn(3, 4))
            def forward(self, x):
                return self.matrix @ x + self.matrix @ (x + 1)
        model = prepare_model(Shared())
        before = model.code
        with self.assertRaisesRegex(ValueError, 'shared trainable'):
            normalize_static_matmuls(model)
        self.assertEqual(model.code, before)

    def test_shared_frozen_weight_and_repeated_preparation(self):
        class Shared(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('matrix', torch.randn(3, 4))
            def forward(self, x):
                return self.matrix @ x + self.matrix @ (x + 1)
        model = Shared()
        converted = prepare_model(model)
        self.assertEqual(len(normalize_static_matmuls(converted)), 2)
        self.assertEqual(normalize_static_matmuls(converted), [])
        x = torch.randn(4, 5)
        torch.testing.assert_close(converted(x), model(x))

    def test_inplace_activation_is_preserved(self):
        class Inplace(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('matrix', torch.eye(3))
            def forward(self, x):
                x.add_(1)
                return x @ self.matrix
        model = Inplace()
        _, converted, _ = self.normalized(model)
        torch.testing.assert_close(converted(torch.zeros(2, 3)), model(torch.zeros(2, 3)))

    def test_mutated_buffer_and_its_view_are_not_constant_weights(self):
        for view in (False, True):
            class Mutable(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.register_buffer('matrix', torch.eye(3))
                def forward(self, x):
                    target = self.matrix[:, :] if view else self.matrix
                    target.add_(x.sum() * 0.01)
                    return x @ self.matrix
            with self.subTest(view=view):
                model = prepare_model(Mutable())
                expected = copy.deepcopy(model)
                self.assertEqual(normalize_static_matmuls(model), [])
                for _ in range(2):
                    x = torch.randn(2, 3)
                    torch.testing.assert_close(model(x), expected(x))

    def test_detached_shared_parameter_is_not_frozen_snapshot(self):
        class Detached(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(3, 3, bias=False)
            def forward(self, x):
                return self.fc(x) + x @ self.fc.weight.detach().T
        with self.assertRaisesRegex(ValueError, 'shared trainable'):
            normalize_static_matmuls(prepare_model(Detached()))

    def test_parameter_shared_across_fx_children_is_not_split(self):
        parameter = nn.Parameter(torch.randn(3, 4))
        class Child(nn.Module):
            def __init__(self):
                super().__init__()
                self.matrix = parameter
            def forward(self, x):
                return self.matrix @ x
        model = nn.Module()
        model.first = prepare_model(Child())
        model.second = prepare_model(Child())
        with self.assertRaisesRegex(ValueError, 'shared trainable'):
            normalize_static_matmuls(model)

    def test_dynamic_out_matmul_is_not_changed(self):
        class DynamicOut(nn.Module):
            def forward(self, x, y, out):
                return torch.matmul(x, y, out=out)
        model = torch.fx.symbolic_trace(DynamicOut())
        code = model.code
        self.assertEqual(normalize_static_matmuls(model), [])
        self.assertEqual(model.code, code)

    def test_view_as_write_keeps_buffer_dynamic(self):
        class Mutable(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('matrix', torch.eye(3))
            def forward(self, x):
                self.matrix.view_as(x).add_(x.sum() * 0.01)
                return x @ self.matrix
        model = prepare_model(Mutable())
        expected = copy.deepcopy(model)
        self.assertEqual(normalize_static_matmuls(model), [])
        torch.testing.assert_close(model(torch.ones(3, 3)), expected(torch.ones(3, 3)))

    def test_leaf_module_state_alias_is_not_a_frozen_weight(self):
        class Stateful(nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = nn.BatchNorm1d(9)
            def forward(self, x):
                normalized = self.bn(x)
                return x.reshape(-1, 3) @ self.bn.running_mean.reshape(3, 3), normalized
        model = prepare_model(Stateful()).train()
        expected = copy.deepcopy(model)
        self.assertEqual(normalize_static_matmuls(model), [])
        x = torch.arange(18, dtype=torch.float32).reshape(2, 9)
        torch.testing.assert_close(model(x), expected(x))

    def test_foreach_write_keeps_buffer_dynamic(self):
        class Mutable(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('matrix', torch.eye(2))
            def forward(self, x):
                torch._foreach_add_([self.matrix], x.sum())
                return x @ self.matrix
        model = prepare_model(Mutable())
        expected = copy.deepcopy(model)
        self.assertEqual(normalize_static_matmuls(model), [])
        torch.testing.assert_close(model(torch.ones(2, 2)), expected(torch.ones(2, 2)))

    def test_operator_hook_is_not_silently_discarded(self):
        model = prepare_model(MatrixModel((3, 4)))
        model.module_matmul.register_forward_hook(lambda module, args, output: output * 2)
        x = torch.randn(4, 2)
        expected = model(x)
        self.assertEqual(normalize_static_matmuls(model), [])
        torch.testing.assert_close(model(x), expected)

    def test_parent_hook_preserves_child_source_attributes(self):
        class Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.child = prepare_model(MatrixModel((3, 4)))
            def forward(self, x):
                return self.child(x)
        model = Wrapper()
        # hook 返回 None，不改变 forward 参数；它只更新同一块源状态。
        def update(owner, args):
            owner.child.matrix.add_(1)
        model.register_forward_pre_hook(update)
        expected = copy.deepcopy(model)
        self.assertEqual(normalize_static_matmuls(model), [])
        self.assertTrue(hasattr(model.child, 'matrix'))
        x = torch.randn(4, 2)
        torch.testing.assert_close(model(x), expected(x))


if __name__ == '__main__':
    unittest.main()
