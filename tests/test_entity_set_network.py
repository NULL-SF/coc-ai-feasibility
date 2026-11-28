import torch
from training.entity_set_network import EntitySetNetwork


def example():
    torch.manual_seed(19)
    model = EntitySetNetwork(width=16, heads=4, layers=1, query_chunk=2).eval()
    entities = torch.randn(2, 4, 16)
    entity_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    operations = torch.randn(2, 3, 16)
    operation_mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    coordinates = torch.rand(5, 2)
    position_mask = torch.ones(2, 3, 5, dtype=torch.bool)
    position_mask[0, 0, 2] = False
    spatial = torch.tensor([[1, 0, 1], [1, 0, 1]], dtype=torch.bool)
    return model, entities, entity_mask, operations, operation_mask, coordinates, position_mask, spatial


def test_joint_masks_and_entity_permutation():
    model, *args = example()
    logits = model(*args)
    assert logits.shape == (2, 3, 6)
    assert not torch.isfinite(logits[0, 0, 2])
    assert not torch.isfinite(logits[0, 1, 0])
    assert torch.isfinite(logits[0, 1, -1])
    assert not torch.isfinite(logits[0, 2]).any()
    perm = torch.tensor([2, 0, 3, 1])
    altered = list(args); altered[0] = args[0][:, perm]; altered[1] = args[1][:, perm]
    torch.testing.assert_close(logits, model(*altered), atol=2e-6, rtol=2e-6)
    altered = list(args); altered[0] = args[0].clone(); altered[0][~args[1]] = 1e4
    torch.testing.assert_close(logits, model(*altered), atol=2e-6, rtol=2e-6)


def test_joint_log_probability_and_gradients():
    model, *args = example()
    logits = model(*args)
    dist = model.distribution(logits)
    choices = torch.tensor([0, 11])
    loss = -dist.log_prob(choices).mean()
    loss.backward()
    assert model.position_score[0].weight.grad.norm() > 0
    assert model.operation_attention.in_proj_weight.grad.norm() > 0
    torch.testing.assert_close(dist.log_prob(choices), model.distribution(model(*args)).log_prob(choices))


def test_no_legal_actions_rejected():
    model, *args = example()
    args[3] = torch.zeros_like(args[3])
    try:
        model(*args)
    except ValueError as exc:
        assert 'No legal action' in str(exc)
    else:
        raise AssertionError('Expected invalid mask rejection')


def test_equal_score_action_mass_independent_of_number_of_cells():
    model, *args = example()
    with torch.no_grad():
        for p in model.parameters(): p.zero_()
    args[5][0, 0, :] = True
    logits = model(*args)
    probabilities = model.distribution(logits).probs.reshape(2, 3, 6)
    torch.testing.assert_close(probabilities[0, 0].sum(), probabilities[0, 1].sum())


def test_query_chunk_preserves_logits_and_gradients():
    from copy import deepcopy
    small, *args = example()
    large = deepcopy(small); large.query_chunk = 128
    lhs=small(*args);rhs=large(*args)
    torch.testing.assert_close(lhs,rhs,atol=2e-6,rtol=2e-6)
    small.distribution(lhs).log_prob(torch.tensor([0,11])).sum().backward()
    large.distribution(rhs).log_prob(torch.tensor([0,11])).sum().backward()
    for a,b in zip(small.parameters(),large.parameters()):
        if a.grad is not None:
            torch.testing.assert_close(a.grad,b.grad,atol=3e-6,rtol=3e-5)

if __name__ == '__main__':
    test_joint_masks_and_entity_permutation()
    test_joint_log_probability_and_gradients()
    test_no_legal_actions_rejected()
    test_equal_score_action_mass_independent_of_number_of_cells()
    test_query_chunk_preserves_logits_and_gradients()
    print('entity set checks passed')
