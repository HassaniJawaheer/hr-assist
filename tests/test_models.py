from unittest.mock import Mock

import numpy as np
import pytest

from hr_assist.models import encode_passages


@pytest.mark.parametrize("remaining_tokens", [-1, 0, 1])
def test_embedding_checks_prefixed_input_before_inference(budget, remaining_tokens):
    text = "p" * budget.settings.chunk_max_tokens
    prefixed = budget.settings.embedding_passage_prefix + text
    budget.embedding_limit = len(budget.embedding.encode(prefixed)) + remaining_tokens
    model = Mock()
    model.encode.return_value = np.array([[1.0, 0.0]])
    assert budget.fits(text)
    if remaining_tokens < 0:
        with pytest.raises(ValueError, match="avec son préfixe"):
            encode_passages(model, [text], budget)
        model.encode.assert_not_called()
    else:
        embeddings = encode_passages(model, [text], budget)
        assert model.encode.call_args.args[0] == [prefixed]
        np.testing.assert_array_equal(embeddings, [[1.0, 0.0]])
        assert embeddings.dtype == np.float32
