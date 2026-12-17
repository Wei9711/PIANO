"""Check tensor indices on each small sparse graph constructed in the tests."""

import pytest
import torch


@pytest.fixture(autouse=True)
def check_sparse_inputs():
    with torch.sparse.check_sparse_tensor_invariants():
        yield
