import pytest
import torch

from src.data.builders.embed_texts import pool


def test_the_last_state_is_the_last_token_that_is_not_padding_on_either_side():
    state = torch.arange(8.0).reshape(2, 4, 1)
    right = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
    left = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])
    assert pool(state, right, "last").flatten().tolist() == [1.0, 7.0]
    assert pool(state, left, "last").flatten().tolist() == [3.0, 7.0]
    assert pool(state, right, "first").flatten().tolist() == [0.0, 4.0]
    with pytest.raises(ValueError, match="pooling"):
        pool(state, right, "mean")
