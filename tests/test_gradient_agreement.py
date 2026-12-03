import csv

import torch

from specgen.config import Config
from specgen.models import Generalist
from specgen.pareto.agreement import agreement_direction, refine_agreement, try_layer
from specgen.pareto.explore import checkpoint
from specgen.pipeline import GeneralistRun
from specgen.tracking import start_run


def test_agreement_and_rollback():
    gradients = torch.tensor([[2., -3., 1., 0.]] * 9 + [[4., -1., -2., -1.]])
    direction, mask, pos, neg, zero = agreement_direction(gradients)
    torch.testing.assert_close(direction, torch.tensor([2.2, -2.8, 0., 0.]))
    assert [int(m.sum()) for m in (mask, pos, neg, zero)] == [2, 1, 1, 1]
    param = torch.ones(4)
    before = torch.zeros(10)
    attempts = []

    def worse():
        attempts.append(param.clone())
        return torch.tensor([-1.] * 9 + [1.])

    assert try_layer([param], [direction], 1., before, worse) == (0., [0])
    assert len(attempts) == 6
    torch.testing.assert_close(param, torch.ones(4))
    rate, changed = try_layer([param], [direction], 1., before, lambda: before - 1)
    assert rate == 1 and changed == [2]
    assert param[0] < 1 < param[1]


def test_majority_threshold_and_minibatch_acceptance():
    # Columns with exactly 7, 6 and 5 positive votes.
    votes = torch.ones(10, 3)
    for column, dissent in enumerate((3, 4, 5)):
        votes[-dissent:, column] = -1
    assert agreement_direction(votes, 3)[1].tolist() == [True, False, False]
    assert agreement_direction(votes, 4)[1].tolist() == [True, True, False]
    grads = torch.ones(10, 4)
    grads[-1, 0] = -100
    grads[-2:, 1] = -100
    grads[-3:, 2] = -100
    grads[-2:, 3] = 0
    for limit, expected in enumerate(([0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 1])):
        direction, mask, *_ = agreement_direction(-grads, limit)
        assert mask.tolist() == expected
        torch.testing.assert_close(direction, -torch.tensor(expected).float())
    before = torch.zeros(10)
    after = torch.tensor([-1.] * 8 + [1., 1.])
    param = torch.ones(1)
    assert try_layer([param], [param.clone()], 1., before, lambda: after, 1)[0] == 0
    assert try_layer([param], [param.clone()], 1., before, lambda: after, 2)[0] == 1
    assert try_layer([param], [torch.ones(1)], 1., before, lambda: after + 1, 2)[0] == 0


def test_repeated_agreement_counts_unique_coordinates_once(tmp_path):
    rt = start_run(Config(results_root=str(tmp_path), device="cpu", bs=2, refine_steps=2, refine_every=1))
    model = Generalist("cnn")
    # Identical heads and targets give identical gradients on both steps.
    for head in model.heads:
        head.load_state_dict(model.heads[0].state_dict())
    data = (torch.full((2, 56, 56), 128, dtype=torch.uint8), torch.ones(2, 10))
    start = checkpoint(rt, model, "source", data)
    gen = GeneralistRun(data, data, data, model, start, source=start)
    result = refine_agreement(rt, gen)
    with rt.path("reports", "generalist_gradient_agreement.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8
    for row in rows:
        assert sum(int(row[k]) for k in ("positive", "negative", "mixed", "zero")) == int(row["inspected"])
        assert int(row["changed"]) <= int(row["agreed"])
    assert sum(int(r["inspected"]) for r in rows[:4]) == 9456
    for row in rows[4:]:
        assert int(row["agreed_events"]) > int(row["unique_agreed"]) > 0
    for p in result["history"]:
        for name, value in p["state"].items():
            if name.startswith("heads."):
                assert torch.equal(value, start["state"][name])
