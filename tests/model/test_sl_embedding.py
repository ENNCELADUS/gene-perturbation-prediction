"""The gene-knowledge, cell-set model: the untrained model predicts the gene mean, the
pair score does not change with the order of the two genes, the order and the number of
the cells do not change the output, and a line without cells reads its basal mean
token."""

from __future__ import annotations

import pytest
import torch

from src.model.sl_embedding import (
    CENTERED,
    FUSIONS,
    GENE_MERGES,
    KNOWLEDGE_FORMS,
    HEADS,
    CONTEXT_MERGES,
    PAIR_WIDTH,
    WIDTH,
    ContextRead,
    GeneLineModel,
    Line,
    pair_in_line,
)

GENES, EXPRESSION, CELL = 12, 6, 8


NO_PAIR = torch.zeros(4, 0)  # the line head of ``model()`` reads no pair-in-line


def model(
    seed: int = 0,
    line_input: str = "model",
    pair_width: int = 0,
    head: str = "full",
    gene_context_inputs: dict | None = None,
    context_inputs: dict | None = None,
    cell_readout: tuple[int, int] | None = None,
    fusion: str = "hadamard",
    knowledge: tuple[str, int | None] | None = None,
    input_norm: bool = False,
    pair_features: bool = False,
) -> GeneLineModel:
    torch.manual_seed(seed)
    present = torch.ones(GENES, dtype=torch.bool)
    present[3] = False
    built = GeneLineModel(
        {"text": (torch.randn(GENES, 5), present)},
        expression_dim=EXPRESSION,
        cell_dim=CELL,
        hidden=16,
        head_hidden=16,
        head=head,
        gene_context_inputs=gene_context_inputs or {},
        context_inputs=context_inputs or {},
        gene_in_line={"own": 3},
        line_input=line_input,
        pair_in_line=pair_width,
        cell_readout=cell_readout,
        fusion=fusion,
        knowledge=knowledge,
        input_norm=input_norm,
        pair_features=pair_features,
    )
    # a trained state: the zero layers and the deviation are no longer zero
    for parameter in (built.mean_token[-1].weight, built.cell_token[-1].weight,
                      built.deviation):  # fmt: skip
        torch.nn.init.normal_(parameter, std=0.5)
    return built


def inputs(lines: int = 3, cells: int = 7):
    return (
        torch.randn(lines, EXPRESSION),
        torch.randn(lines, cells, CELL),
        torch.ones(lines, cells, dtype=torch.bool),
    )


def test_untrained_model_predicts_the_gene_mean():
    torch.manual_seed(0)
    fresh = GeneLineModel(
        {"text": (torch.randn(GENES, 5), torch.ones(GENES, dtype=torch.bool))},
        expression_dim=EXPRESSION, cell_dim=CELL, hidden=16, head_hidden=16,
        head="full", gene_context_inputs={}, context_inputs={},
        gene_in_line={}, line_input="model", pair_in_line=0,
    )  # fmt: skip
    z = fresh.dependency(fresh.gene_vectors()[:-1], fresh.tokens(*inputs()))
    assert z.shape == (3, GENES) and torch.all(z == 0)


def test_gene_vectors_end_with_a_zero_row_and_backbone_leaves_the_head_out():
    built = model()
    u = built.gene_vectors()
    assert u.shape == (GENES + 1, WIDTH) and torch.all(u[-1] == 0)
    head = {id(p) for p in built.head.parameters()}
    assert head and not head & {id(p) for p in built.backbone()}
    assert head == {id(p) for p in built.head_parameters()}
    assert len(built.backbone()) + len(head) + len(built.line_parameters()) == len(
        list(built.parameters())
    )


def test_cell_order_and_cell_count_do_not_change_the_embedding():
    built = model()
    expression, cells, mask = inputs()
    u = built.gene_vectors()[:-1]
    mean, tokens, mask, *_ = built.tokens(expression, cells, mask)
    base = built.embed(u, Line(mean, tokens, mask))
    order = torch.randperm(cells.shape[1])
    shuffled = built.embed(u, Line(mean, tokens[:, order], mask))
    assert torch.allclose(base, shuffled, atol=1e-5)
    twice = torch.cat([tokens, tokens], dim=1)
    both = torch.cat([mask, mask], dim=1)
    assert torch.allclose(base, built.embed(u, Line(mean, twice, both)), atol=1e-5)


def test_a_line_without_cells_reads_its_mean_token():
    built = model()
    expression, cells, mask = inputs()
    mask[1] = False  # the second line has no cell
    u = built.gene_vectors()[:-1]
    line = built.tokens(expression, cells, mask)
    mixed = built.embed(u, line)
    alone = built.embed(u, Line(line.mean))
    assert torch.allclose(mixed[1], alone[1], atol=1e-6)
    assert not torch.allclose(mixed[0], alone[0], atol=1e-3)
    assert torch.isfinite(mixed).all()


def test_pair_score_is_the_same_for_both_orders_and_ignores_padding():
    built = model()
    expression, cells, mask = inputs(lines=1)
    u = built.gene_vectors()
    a, b = torch.tensor([0, 2, -1, 5]), torch.tensor([1, 4, 3, 5])
    flag = torch.tensor([True, True, False, True])
    line = built.tokens(expression, cells, mask).one(0)
    forward = built.pair(u[a], u[b], flag, line)
    backward = built.pair(u[b], u[a], flag, line)
    assert torch.allclose(forward, backward, atol=1e-5)
    padded = Line(
        line.mean,
        torch.cat([line.cells, torch.randn(3, WIDTH)]),
        torch.cat([line.mask, torch.zeros(3, dtype=torch.bool)]),
    )
    assert torch.allclose(forward, built.pair(u[a], u[b], flag, padded), atol=1e-5)
    without = built.pair(u[a], u[b], flag, Line(line.mean))
    assert torch.isfinite(without).all() and not torch.allclose(forward, without)


def test_pair_score_stays_finite_when_two_genes_read_different_cells():
    """Sharp weights on different cells: the product of the two genes' weights
    underflows to zero in every cell, and the pair's weights must still be finite."""
    built = model()
    with torch.no_grad():
        built.query.weight.copy_(torch.eye(WIDTH) * 400.0)
    cells = torch.zeros(50, WIDTH)
    cells[0, 0] = cells[1, 1] = 4.0
    u_a, u_b = torch.zeros(1, WIDTH), torch.zeros(1, WIDTH)
    u_a[0, 0] = u_b[0, 1] = 4.0
    mask = torch.ones(50, dtype=torch.bool)
    alpha_a = built.weights(u_a, cells[None], mask[None])[0]
    alpha_b = built.weights(u_b, cells[None], mask[None])[0]
    assert float((alpha_a * alpha_b).sum().detach()) == 0.0  # it underflows
    score = built.pair(
        u_a, u_b, torch.ones(1, dtype=torch.bool), Line(torch.zeros(WIDTH), cells, mask)
    )
    assert torch.isfinite(score).all()


def test_line_term_starts_at_zero_and_is_the_same_for_both_orders():
    built = model()
    expression, cells, mask = inputs(lines=1)
    u = built.gene_vectors()
    a, b = torch.tensor([0, 2, -1, 5]), torch.tensor([1, 4, 3, 5])
    flag = torch.tensor([True, True, False, True])
    line = built.tokens(expression, cells, mask).one(0)
    own = torch.randn(GENES + 1, 3)
    start = built.line_term(
        u[a], u[b], flag, {"own": own[a]}, {"own": own[b]}, NO_PAIR, line
    )
    assert start.shape == (4,) and torch.all(start == 0)
    torch.nn.init.normal_(built.line_head[-1].weight, std=0.5)
    forward = built.line_term(
        u[a], u[b], flag, {"own": own[a]}, {"own": own[b]}, NO_PAIR, line
    )
    backward = built.line_term(
        u[b], u[a], flag, {"own": own[b]}, {"own": own[a]}, NO_PAIR, line
    )
    assert forward.abs().sum() > 0 and torch.allclose(forward, backward, atol=1e-5)
    other = built.line_term(
        u[a], u[b], flag, {"own": own[b]}, {"own": own[b]}, NO_PAIR, line
    )
    assert not torch.allclose(forward, other)  # the gene-in-line features are read
    no_cells = built.line_term(
        u[a], u[b], flag, {"own": own[a]}, {"own": own[b]}, NO_PAIR, Line(line.mean)
    )
    assert torch.isfinite(no_cells).all()
    with_line = {id(p) for p in built.line_parameters()}
    assert with_line and not with_line & {id(p) for p in built.backbone()}
    assert not with_line & {id(p) for p in built.head.parameters()}


def test_the_genes_input_reads_no_line_token_and_no_gene_deviation():
    built = model(line_input="genes")
    torch.nn.init.normal_(built.line_head[-1].weight, std=0.5)
    expression, cells, mask = inputs(lines=1)
    a, b = torch.tensor([0, 2, -1, 5]), torch.tensor([1, 4, 3, 6])
    flag = torch.tensor([True, True, False, True])
    own = torch.randn(GENES + 1, 3)
    line = built.tokens(expression, cells, mask).one(0)

    def term(mean: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
        u = built.line_vectors()
        return built.line_term(
            u[a], u[b], flag, {"own": own[a]}, {"own": own[b]}, NO_PAIR,
            line._replace(mean=mean),
        )  # fmt: skip

    mean = line.mean
    base = term(mean, own)
    assert base.abs().sum() > 0
    assert torch.allclose(base, term(mean + 3.0, own))  # another basal mean token
    with torch.no_grad():
        built.deviation.add_(1.0)
    assert torch.allclose(base, term(mean, own))  # another gene deviation
    moved = own.clone()
    moved[0] += 2.0
    assert not torch.allclose(base, term(mean, moved))  # a gene-in-line feature


def test_the_genes_input_is_the_same_for_both_orders_and_reads_a_zero_anchor():
    built = model(line_input="genes")
    torch.nn.init.normal_(built.line_head[-1].weight, std=0.5)
    u = built.line_vectors()
    assert u.shape == (GENES + 1, WIDTH) and torch.all(u[-1] == 0)
    a, b = torch.tensor([0, 2, -1, 5]), torch.tensor([1, 4, 3, 6])
    flag = torch.tensor([True, True, False, True])
    own = torch.randn(GENES + 1, 3)
    own[-1] = 0.0
    line = Line(torch.randn(WIDTH))
    forward = built.line_term(
        u[a], u[b], flag, {"own": own[a]}, {"own": own[b]}, NO_PAIR, line
    )
    backward = built.line_term(
        u[b], u[a], flag, {"own": own[b]}, {"own": own[a]}, NO_PAIR, line
    )
    assert torch.isfinite(forward).all()
    assert torch.allclose(forward, backward, atol=1e-5)


@pytest.mark.parametrize("head", HEADS)
def test_every_head_form_is_the_same_for_both_orders_and_reads_a_zero_anchor(head):
    built = model(head=head, context_inputs={"text": (4, "head_film")})
    expression, cells, mask = inputs(lines=1)
    u = built.gene_vectors()
    a, b = torch.tensor([0, 2, -1, 5]), torch.tensor([1, 4, 3, 5])
    flag = torch.tensor([True, True, False, True])
    text = {"text": torch.randn(1, 4)}

    def read() -> Line:
        line = built.tokens(expression, cells, mask, text).one(0)
        if head not in ("decoupled", *CENTERED):
            return line
        # the reference input: one line for decoupled, a block for a centred head
        none = {"text": torch.zeros(1, 4)}
        reference = built.tokens(torch.zeros(1, EXPRESSION), inputs=none)
        return line._replace(
            reference=reference.one(0) if head == "decoupled" else reference
        )

    line = read()
    forward = built.pair(u[a], u[b], flag, line)
    assert forward.shape == (4,) and torch.isfinite(forward).all()
    assert torch.allclose(forward, built.pair(u[b], u[a], flag, line), atol=1e-5)
    assert forward.std() > 0  # the head reads the pair
    # the untrained FiLM of the head is the head; a trained one is not, and it is
    # still the same for both orders
    plain = built.pair(u[a], u[b], flag, line._replace(head=None))
    assert torch.equal(forward, plain)
    torch.nn.init.normal_(built.line_token["text"][-1].weight, std=0.5)
    line = read()
    filmed = built.pair(u[a], u[b], flag, line)
    assert not torch.allclose(filmed, plain)
    assert torch.allclose(filmed, built.pair(u[b], u[a], flag, line), atol=1e-5)
    # the FiLM of the head trains with the head, not with stage one
    film = {id(p) for p in built.line_token.parameters()}
    assert film <= {id(p) for p in built.head_parameters()}
    assert not film & {id(p) for p in built.backbone()}


@pytest.mark.parametrize("merge", CONTEXT_MERGES)
def test_an_untrained_context_input_leaves_the_model_as_it_is(merge):
    built = model(context_inputs={"text": (4, merge)})
    expression, cells, mask = inputs()
    u = built.gene_vectors()
    text = {"text": torch.randn(3, 4)}
    # the line without the input
    base = Line(built.mean_token(expression), built.cell_token(cells), mask)
    line = built.tokens(expression, cells, mask, text)
    a, b, flag = torch.tensor([0, 2]), torch.tensor([1, 4]), torch.tensor([True, True])

    def outputs(block: Line) -> tuple[torch.Tensor, torch.Tensor]:
        return built.embed(u[:-1], block), built.pair(u[a], u[b], flag, block.one(1))

    if merge == "attention":
        # the zero token takes its share of the softmax: one cell in eight
        assert line.cells.shape[1] == cells.shape[1] + 1 and line.mask[:, -1].all()
        assert torch.allclose(outputs(line)[0], outputs(base)[0], atol=0.5)
        no_cells = built.tokens(expression, None, None, text)
        assert torch.equal(
            built.embed(u[:-1], no_cells), built.embed(u[:-1], Line(base.mean))
        )
    else:
        for got, want in zip(outputs(line), outputs(base)):
            assert torch.equal(got, want)
    # trained, the input changes the output, and another line's input another way
    for parameter in built.line_token["text"][-1].parameters():
        torch.nn.init.normal_(parameter, std=0.5)
    line = built.tokens(expression, cells, mask, text)
    moved = built.tokens(expression, cells, mask, {"text": text["text"].roll(1, 0)})
    part = 1 if merge == "head_film" else 0  # the head's FiLM is not in V
    assert not torch.allclose(outputs(line)[part], outputs(base)[part])
    assert not torch.allclose(outputs(line)[part], outputs(moved)[part])
    assert all(torch.isfinite(t).all() for t in outputs(line))


@pytest.mark.parametrize("merge", GENE_MERGES)
def test_a_gene_context_input_enters_the_basal_state_of_its_gene(merge):
    built = model(gene_context_inputs={"copy": (3, merge)})
    expression, cells, mask = inputs()
    u = built.gene_vectors()
    table = torch.randn(3, GENES + 1, 3)
    table[:, -1] = 0.0
    line = built.tokens(expression, cells, mask)._replace(genes={"copy": table})
    index = torch.arange(GENES)
    base = built.embed(u[:-1], line._replace(genes=None), {"copy": torch.zeros(3)})
    assert torch.equal(built.embed(u[:-1], line, line.of(index)), base)  # untrained
    torch.nn.init.normal_(built.gene_input["copy"].weight, std=0.5)
    got = built.embed(u[:-1], line, line.of(index))
    assert not torch.allclose(got, base)
    # only the gene whose input moves changes
    table[:, 4] += 1.0
    moved = built.embed(u[:-1], line, line.of(index))
    changed = (moved - got).abs().sum(dim=(0, 2)) > 0
    assert changed.tolist() == [g == 4 for g in range(GENES)]
    # the pair reads the two genes' inputs and a zero anchor stays zero
    a, b = torch.tensor([0, -1]), torch.tensor([4, 4])
    flag = torch.tensor([True, False])
    one = line.one(0)
    forward = built.pair(u[a], u[b], flag, one, one.of(a), one.of(b))
    backward = built.pair(u[b], u[a], flag, one, one.of(b), one.of(a))
    assert torch.isfinite(forward).all()
    assert torch.allclose(forward, backward, atol=1e-5)
    assert torch.all(built.gene_pair(u[a], u[b], one, one.of(a), one.of(b))[0][1] == 0)
    with pytest.raises(TypeError):
        built.embed(
            u[:-1], line
        )  # a model with a gene-level context input does not run without it


def subgroup_world(subgroups: int = 5):
    """A trained model with the subgroup readout, a block of 3 lines with
    ``subgroups`` soft subgroups each, and the genes' vectors."""
    built = model(head="linear", cell_readout=(16, 4))
    expression, cells, mask = inputs(cells=subgroups)
    prior = torch.rand(3, subgroups).softmax(dim=1)
    return built, (expression, cells, mask, prior), built.gene_vectors()[:-1]


def test_one_subgroup_is_the_mean_cell_embedding_and_has_no_spread_term():
    """SL protocol §27: with one subgroup the basal state is the token of the mean
    cell embedding and the two pair spread terms are 0."""
    built, (expression, cells, mask, prior), u = subgroup_world(1)
    line = built.tokens(expression, cells, mask, prior=prior)
    with torch.no_grad():
        state = (line.mean + line.cells[:, 0]).unsqueeze(1)
        assert torch.allclose(built.embed(u, line), u * state, atol=1e-6)
        v_a, _, cell = built.gene_pair(u[:4], u[4:8], line.one(0))
        assert torch.allclose(v_a, u[:4] * state[0], atol=1e-6)
        assert cell.shape == (4, 2 * WIDTH) and cell.abs().max() < 1e-6


def test_the_subgroup_readout_reads_the_spread_and_not_the_order_or_the_padding():
    built, (expression, cells, mask, prior), u = subgroup_world()
    flag = torch.tensor([1.0, 0.0, 1.0, 0.0])

    def score(cells, mask, prior, a=slice(0, 4), b=slice(4, 8)) -> torch.Tensor:
        line = built.tokens(expression, cells, mask, prior=prior).one(0)
        return built.pair(u[a], u[b], flag, line)

    with torch.no_grad():
        own = score(cells, mask, prior)
        assert torch.allclose(own, score(cells, mask, prior, slice(4, 8), slice(0, 4)))
        order = torch.randperm(cells.shape[1])
        moved = score(cells[:, order], mask[:, order], prior[:, order])
        assert torch.allclose(own, moved, atol=1e-5)
        padded = score(
            torch.cat([cells, torch.randn(3, 2, CELL)], dim=1),
            torch.cat([mask, torch.zeros(3, 2, dtype=torch.bool)], dim=1),
            torch.cat([prior, torch.zeros(3, 2)], dim=1),
        )
        assert torch.allclose(own, padded, atol=1e-5)
        # the subgroups pooled to their weighted mean: another score, so the readout
        # is not a function of the mean
        pooled = (prior.unsqueeze(-1) * cells).sum(dim=1, keepdim=True)
        one = score(pooled, mask[:, :1], torch.ones(3, 1))
        assert not torch.allclose(own, one, atol=1e-3)
        # a line of the block without cells reads its basal mean token alone
        mask[1], prior[1] = False, 0.0
        line = built.tokens(expression, cells, mask, prior=prior)
        assert torch.allclose(built.embed(u, line)[1], u * line.mean[1], atol=1e-6)


def test_the_untrained_subgroup_readout_predicts_the_gene_mean_and_trains():
    torch.manual_seed(0)
    fresh = GeneLineModel(
        {"text": (torch.randn(GENES, 5), torch.ones(GENES, dtype=torch.bool))},
        expression_dim=EXPRESSION, cell_dim=CELL, hidden=16, head_hidden=16,
        head="linear", gene_context_inputs={}, context_inputs={},
        gene_in_line={}, line_input="model", pair_in_line=0, cell_readout=(16, 4),
    )  # fmt: skip
    expression, cells, mask = inputs(cells=5)
    mask[2] = False  # a line without cells in the block
    prior = mask / mask.sum(dim=1, keepdim=True).clamp(min=1)
    line = fresh.tokens(expression, cells, mask, prior=prior)
    z = fresh.dependency(fresh.gene_vectors()[:-1], line)
    assert torch.all(z == 0)
    z.sum().backward()
    assert all(
        torch.isfinite(p.grad).all() for p in fresh.parameters() if p.grad is not None
    )
    assert fresh.cell_token[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("fusion", [f for f in FUSIONS if f != "loading"])
def test_every_fusion_is_the_same_for_both_orders_and_reads_a_zero_anchor(fusion):
    """SL protocol §9: a gene without a vector has a zero embedding in every fusion,
    and the embedding of a gene is the same in a block and in a pair."""
    built = model(head="linear", fusion=fusion)
    for layers in built.fusion.values():  # a trained state: no zero layer
        for parameter in layers.parameters():
            if not parameter.any():
                torch.nn.init.normal_(parameter, std=0.5)
    u = built.gene_vectors()
    line = built.tokens(*inputs())
    a, b = torch.tensor([0, 1, 2, -1]), torch.tensor([4, 5, 6, 7])
    flag = torch.tensor([1.0, 0.0, 1.0, 0.0])
    with torch.no_grad():
        v_a, v_b, _ = built.gene_pair(u[a], u[b], line.one(0))
        assert not v_a[3].any() and v_a[:3].any(dim=1).all() and v_b.any(dim=1).all()
        assert torch.allclose(v_b, built.embed(u[b], line)[0], atol=1e-5)
        one = built.pair(u[a], u[b], flag, line.one(0))
        assert torch.allclose(one, built.pair(u[b], u[a], flag, line.one(0)), atol=1e-5)
        # the fusion reads the line: another line gives another embedding
        assert not torch.allclose(v_b, built.embed(u[b], line)[1], atol=1e-3)


@pytest.mark.parametrize("fusion", FUSIONS[:6])  # not gated, not loading
def test_every_fusion_trains_from_the_zero_token_maps(fusion):
    """The untrained basal state is 0 (zero last layers of the token maps): each
    fusion must still send a gradient to them, or the model never reads the line.
    The ``gated`` form does not: it needs a state at the start (its own test)."""
    torch.manual_seed(0)
    fresh = GeneLineModel(
        {"text": (torch.randn(GENES, 5), torch.ones(GENES, dtype=torch.bool))},
        expression_dim=EXPRESSION, cell_dim=CELL, hidden=16, head_hidden=16,
        head="linear", gene_context_inputs={}, context_inputs={},
        gene_in_line={}, line_input="model", pair_in_line=0, fusion=fusion,
    )  # fmt: skip
    expression = torch.randn(16, EXPRESSION)
    target = expression[:, :1] * torch.randn(1, GENES)  # it changes with the line
    optimizer = torch.optim.Adam(fresh.parameters(), lr=1e-2)
    losses = []
    for _ in range(150):
        z = fresh.dependency(fresh.gene_vectors()[:-1], fresh.tokens(expression))
        loss = (z - target).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert fresh.mean_token[-1].weight.abs().sum() > 0
    assert losses[-1] < 0.7 * losses[0]


def knowledge_world(form: str, width: int | None = 5):
    """The linear-head model without a knowledge context and the same model with one
    (the same weights in every layer they share), the tokens of three lines for each,
    and the zero layer of the form. The third line has no knowledge input."""
    plain = model(head="linear")
    built = model(head="linear", knowledge=(form, width))
    missing, unexpected = built.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected
    assert all(k.startswith(("knowledge.", "context_token.")) for k in missing)
    expression, cells, mask = inputs()
    text = torch.cat([torch.randn(3, 4), torch.ones(3, 1)], dim=1)
    text[2] = 0.0
    line = built.tokens(
        expression, cells, mask, context=None if width is None else text
    )
    last = (
        built.knowledge["adapter"][-1] if form == "adapter" else built.knowledge["out"]
    )
    return plain, built, plain.tokens(expression, cells, mask), line, last.weight


@pytest.mark.parametrize("form", KNOWLEDGE_FORMS)
def test_an_untrained_knowledge_context_leaves_the_model_as_it_is_and_trains(form):
    """SL protocol §11: each form ends in a zero layer, and that layer gets a
    gradient."""
    plain, built, base, line, last = knowledge_world(form)
    u, v = built.gene_vectors(), plain.gene_vectors()
    assert torch.equal(u[:, :WIDTH], v)
    assert u.shape[1] == WIDTH * (2 if form.endswith("attention") else 1)
    a, b, flag = torch.tensor([0, 2]), torch.tensor([1, 4]), torch.tensor([True, True])
    score = built.pair(u[a], u[b], flag, line.one(1))
    assert torch.equal(score, plain.pair(v[a], v[b], flag, base.one(1)))
    assert torch.equal(built.embed(u[:-1], line), plain.embed(v[:-1], base))
    score.sum().backward()
    assert last.grad.abs().sum() > 0
    # the pair-level form is a part of the pair head; a per-gene form of the backbone
    side = built.head_parameters() if form == "pair_attention" else built.backbone()
    assert {id(p) for p in built.knowledge_parameters()} <= {id(p) for p in side}


@pytest.mark.parametrize("form", KNOWLEDGE_FORMS)
def test_a_trained_knowledge_context_reads_the_gene_and_the_line(form):
    _, built, _, line, last = knowledge_world(form)
    torch.nn.init.normal_(last, std=0.5)
    u = built.gene_vectors()
    a, b = torch.tensor([0, 2, -1]), torch.tensor([1, 4, 5])
    flag = torch.ones(3, dtype=torch.bool)

    def score(block: Line, first=a, second=b) -> torch.Tensor:
        return built.pair(u[first], u[second], flag, block)

    one = line.one(0)
    assert torch.allclose(score(one), score(one, b, a), atol=1e-5)
    # the context changes the score, and another line's context another way
    assert not torch.allclose(score(one), score(one._replace(context=None)))
    other = one._replace(context=line.context[1])
    assert not torch.allclose(score(one), score(other))
    # a line without the input is a line without a context
    none = line.one(2)
    assert torch.equal(score(none), score(none._replace(context=None)))
    if form == "pair_attention":
        return
    # a gene without a vector keeps a zero embedding; the change depends on the gene
    assert built.embed(u, line)[:, -1].abs().sum() == 0
    change = built.change(u[:-1, :WIDTH], u[:-1, WIDTH:], line.context[0])
    assert (change - change[0]).abs().sum() > 0
    if form == "attention":  # gene 3 has no knowledge token: the context alone
        assert torch.allclose(change[3], torch.zeros(WIDTH), atol=1e-6)


def test_the_context_read_holds_only_what_the_tokens_cause():
    """SL protocol §12: a row without a knowledge token gives no change, so a
    function of the context alone is not in the block's output."""
    torch.manual_seed(0)
    read = ContextRead(kinds=3)
    context, tokens = torch.randn(4, WIDTH), torch.randn(4, 2, WIDTH)
    tokens[0] = 0.0
    kinds = torch.tensor([1, 2])
    out = read(context, tokens, kinds)
    assert torch.allclose(out[0], torch.zeros(WIDTH), atol=1e-6)
    assert (out[1:].abs().sum(dim=1) > 0).all()
    flipped = read(context, tokens.flip(1), kinds.flip(0))
    assert torch.allclose(out, flipped, atol=1e-5)


def test_the_input_norm_removes_the_scale_of_the_two_inputs():
    """SL protocol §12: with ``input_norm`` the basal mean token and the context
    token do not change with the scale of their inputs; without it the model has
    no parameter more than before."""
    plain = model(head="linear", knowledge=("attention", 5))
    assert not any(k.startswith(("mean_norm", "context_norm")) for k in
                   plain.state_dict())  # fmt: skip
    built = model(head="linear", knowledge=("attention", 5), input_norm=True)
    expression, cells, mask = inputs()
    text = torch.cat([torch.randn(3, 4), torch.ones(3, 1)], dim=1)
    scaled = torch.cat([10 * text[:, :-1], text[:, -1:]], dim=1)
    one = built.tokens(expression, cells, mask, context=text)
    ten = built.tokens(10 * expression, cells, mask, context=scaled)
    assert one.mean.abs().sum() > 0
    assert torch.allclose(one.mean, ten.mean, atol=1e-5)
    assert torch.allclose(one.context, ten.context, atol=1e-5)
    assert torch.equal(ten.context[:, -1], torch.ones(3))
    backbone = {id(p) for p in built.backbone()}
    assert {id(p) for p in built.mean_norm.parameters()} <= backbone
    knowledge = {id(p) for p in built.knowledge_parameters()}
    assert {id(p) for p in built.context_norm.parameters()} <= knowledge


def test_a_knowledge_form_without_an_input_reads_a_constant_token():
    """The trained control: only an attention form, and the same token in every
    line."""
    _, built, _, line, _ = knowledge_world("pair_attention", None)
    assert built.context_token is None
    assert torch.equal(line.context[:, :-1], torch.zeros(3, WIDTH))
    assert torch.equal(line.context[:, -1], torch.ones(3))
    for form in ("adapter", "sum"):
        with pytest.raises(ValueError, match="knowledge"):
            model(knowledge=(form, None))


def test_unknown_forms_are_refused():
    with pytest.raises(ValueError, match="fusion"):
        model(fusion="sum")
    with pytest.raises(ValueError, match="cell_readout"):
        model(head="full", cell_readout=(16, 4))
    with pytest.raises(ValueError, match="cell_readout"):
        model(head="linear", cell_readout=(16, 5))
    with pytest.raises(ValueError, match="head"):
        model(head="deep")
    with pytest.raises(ValueError, match="merge"):
        model(context_inputs={"text": (4, "concat")})
    with pytest.raises(ValueError, match="merge"):
        model(gene_context_inputs={"copy": (3, "token")})


def test_an_unknown_line_input_is_refused():
    with pytest.raises(ValueError, match="line_input"):
        model(line_input="cells")


def pair_world():
    """Five genes and the row of "no gene". Gene 0 has the paralogs 1 and 2, gene 1
    the paralog 0; genes 0 and 1 share the complex partner 3."""
    paralogs = torch.tensor([[1, 2], [0, 5], [5, 5], [5, 5], [5, 5], [5, 5]])
    member = torch.zeros(6, 6, dtype=torch.bool)
    for g, h in ((0, 1), (0, 2), (0, 3), (1, 3)):
        member[g, h] = member[h, g] = True
    partners = torch.tensor(
        [[1, 2, 3], [0, 3, 5], [0, 5, 5], [0, 1, 5], [5, 5, 5], [5, 5, 5]]
    )
    return {
        "value": torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 0.0]),
        "silenced": torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        "present": torch.tensor([True, True, True, True, True, False]),
        "z": torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.0]),
        "paralogs": paralogs,
        "partners": partners,
        "member": member,
    }


def test_pair_in_line_reads_the_other_paralogs_and_the_shared_partners():
    world = pair_world()
    a, b = torch.tensor([0, 1, -1, 0]), torch.tensor([1, 0, 3, 3])
    flag = torch.tensor([True, True, False, False])
    out = pair_in_line(a, b, flag, **world)
    assert out.shape == (4, PAIR_WIDTH)
    # (0, 1): gene 0 keeps the paralog 2 (value 3), gene 1 keeps none; they share
    # the partner 3 (value 4, silenced, z 0.4); gene 0 is silenced, z of gene 1 is 0.2
    expected = [3, 3, 3, 3, 1, 4, 1, 0.4, 1, 0.2, 0, 0]
    assert torch.allclose(out[0], torch.tensor(expected))
    assert torch.equal(out[0], out[1])  # the same for (B, A)
    # an anchor that is no gene: only z of gene B, in the anchor column
    assert torch.allclose(out[2], torch.tensor([0.0] * 11 + [0.4]))
    # an anchor row of the silenced gene 0 and gene 3: silenced(A) z(B) and z(B)
    assert torch.allclose(out[3, 9:], torch.tensor([0.4 + 0.1, 0.4, 0.4]))
    # gene 0's paralogs other than 3 are 1 and 2: the largest 3, the mean 2.5
    assert out[3, 0] == 3 and out[3, 2] == 2.5 and out[3, 4] == 1
    # a paralog that the line does not measure does not count
    world["present"][2] = False
    absent = pair_in_line(a[:1], b[:1], flag[:1], **world)
    assert torch.all(absent[0, :5] == 0)


def test_the_line_head_reads_the_pair_in_line_features():
    built = model(line_input="genes", pair_width=PAIR_WIDTH)
    torch.nn.init.normal_(built.line_head[-1].weight, std=0.5)
    u = built.line_vectors()
    a, b = torch.tensor([0, 2]), torch.tensor([1, 4])
    flag = torch.tensor([True, True])
    own = torch.randn(GENES + 1, 3)
    pair = torch.randn(2, PAIR_WIDTH)

    def term(pair: torch.Tensor) -> torch.Tensor:
        return built.line_term(
            u[a], u[b], flag, {"own": own[a]}, {"own": own[b]}, pair,
            Line(torch.zeros(WIDTH)),
        )  # fmt: skip

    assert not torch.allclose(term(pair), term(pair + 1.0))


def test_a_line_without_cells_takes_the_fusion_of_the_mean_token():
    """SL protocol §13: with ``mean_fusion`` a line with cells keeps ``fusion`` and
    a line without cells takes the other, in a block and in a pair; ``read`` gives
    the gene vector beside ``V``, without a gradient into it when ``fixed``."""
    torch.manual_seed(0)
    present = torch.ones(GENES, dtype=torch.bool)
    built = GeneLineModel(
        {"text": (torch.randn(GENES, 5), present)},
        expression_dim=EXPRESSION, cell_dim=CELL, hidden=16, head_hidden=16,
        head="linear", gene_context_inputs={}, context_inputs={}, gene_in_line={},
        line_input="model", pair_in_line=0, fusion="adapter", mean_fusion="film",
    )  # fmt: skip
    for parameter in (built.mean_token[-1].weight, built.cell_token[-1].weight,
                      built.fusion["adapter"][-1].weight, built.deviation):  # fmt: skip
        torch.nn.init.normal_(parameter, std=0.5)
    expression, cells, mask = inputs()
    mask[1] = False  # the second line has no cell
    line = built.tokens(expression, cells, mask)
    u = built.gene_vectors()[:-1]
    gene, v = built.read(u, line)
    assert torch.equal(gene[0], u) and torch.equal(v, built.embed(u, line))
    h = line.mean[1]
    film = (1 + built.mean_fusion["scale"](h)) * u + built.mean_fusion["shift"](h)
    assert torch.allclose(v[1], film, atol=1e-5)
    adapter = built._fused(built.fusion, "adapter", u, h, None)
    assert not torch.allclose(v[1], adapter, atol=1e-3)
    # a block without any cell: every line takes the mean token's fusion
    assert torch.allclose(built.embed(u, Line(line.mean))[1], v[1], atol=1e-6)
    for i in (0, 1):  # the pair read takes the same fusion as the block
        v_a, v_b, _ = built.gene_pair(u[:4], u[4:8], line.one(i))
        assert torch.allclose(v_a, v[i, :4], atol=1e-5)
        assert torch.allclose(v_b, v[i, 4:8], atol=1e-5)
    _, fixed = built.read(u, Line(line.mean), fixed=True)
    built.zero_grad()
    fixed.sum().backward()
    assert built.deviation.grad is None or not built.deviation.grad.any()
    assert built.mean_token[-1].weight.grad.abs().sum() > 0
    # without the option the model has no parameter more than before
    assert not any(k.startswith("mean_fusion") for k in model().state_dict())


def test_the_state_norm_bounds_the_basal_state_and_keeps_the_start():
    """SL protocol §13: with ``state_norm`` a basal state of any size leaves the
    adapter a part of the line (its hidden units are not all at zero by the size of
    the state alone), and a state near zero is read as it is."""
    sources = {"text": (torch.randn(GENES, 5), torch.ones(GENES, dtype=torch.bool))}

    def build(state_norm: bool) -> GeneLineModel:
        torch.manual_seed(1)
        built = GeneLineModel(
            sources, expression_dim=EXPRESSION, cell_dim=CELL, hidden=16,
            head_hidden=16, head="linear", gene_context_inputs={}, context_inputs={},
            gene_in_line={}, line_input="model", pair_in_line=0, fusion="adapter",
            state_norm=state_norm,
        )  # fmt: skip
        torch.nn.init.normal_(built.fusion["adapter"][-1].weight, std=0.5)
        return built

    plain, normed = build(False), build(True)
    assert not any(k.startswith("state_norm") for k in plain.state_dict())
    u = normed.gene_vectors()[:-1]
    small = Line(1e-3 * torch.randn(4, WIDTH))
    assert torch.allclose(normed.embed(u, small), plain.embed(u, small), atol=1e-5)
    zero = Line(torch.zeros(4, WIDTH))
    assert torch.equal(normed.embed(u, zero), plain.embed(u, zero))
    # a state that puts every hidden unit of the plain adapter far below zero: the
    # plain model gives each line one constant; with the norm a line keeps its part
    down = plain.fusion["adapter"][0].weight[:, WIDTH:]
    large = Line(-torch.linalg.pinv(down)[None] @ (300 + 300 * torch.rand(64, 16, 1)))
    large = Line(large.mean.squeeze(-1))
    with torch.no_grad():
        spread = [m.embed(m.gene_vectors()[:-1], large).std(dim=0).mean().item()
                  for m in (plain, normed)]  # fmt: skip
        v_a, _, _ = normed.gene_pair(u[:4], u[4:8], large.one(0))
        assert torch.allclose(v_a, normed.embed(u[:4], large)[0], atol=1e-5)
    assert spread[0] < 1e-6 < spread[1]


def test_the_gated_fusion_adds_nothing_without_a_state_and_keeps_the_gene():
    """SL protocol §15: the term of the ``gated`` fusion is 0 for a zero basal state
    at every state of its weights; a cell token map without the zero start gives a
    state at the start, and the untrained ``V`` is still the gene vector."""
    torch.manual_seed(0)
    sources = {"text": (torch.randn(GENES, 5), torch.ones(GENES, dtype=torch.bool))}
    built = GeneLineModel(
        sources, expression_dim=EXPRESSION, cell_dim=CELL, hidden=16, head_hidden=16,
        head="linear", gene_context_inputs={}, context_inputs={}, gene_in_line={},
        line_input="model", pair_in_line=0, fusion="gated", cell_readout=(16, 4),
        cell_token_zero_start=False,
    )  # fmt: skip
    u = built.gene_vectors()[:-1]
    expression, cells, mask = inputs(lines=3, cells=1)
    line = built.tokens(expression, cells, mask, prior=torch.ones(3, 1))
    assert line.cells.abs().sum() > 0  # the state does not start at zero
    assert torch.equal(built.embed(u, line), u.expand(3, -1, -1))  # W_up is zero
    for layer in built.fusion.values():
        torch.nn.init.normal_(layer.weight, std=0.5)
    zero = Line(torch.zeros(3, WIDTH))
    assert torch.equal(built.embed(u, zero), u.expand(3, -1, -1))
    moved = built.embed(u, line)
    assert not torch.allclose(moved, u.expand(3, -1, -1), atol=1e-3)
    assert not torch.allclose(moved[0], moved[1], atol=1e-3)  # it reads the line
    names = {n.split(".")[0] for n, p in built.named_parameters()
             if any(p is q for q in built.basal_parameters())}  # fmt: skip
    assert names == {"mean_token", "cell_token", "query", "spread", "fusion"}


def test_the_loading_fusion_gives_each_gene_its_own_weights_on_the_state():
    """SL protocol §15: ``V = u + l_g * h``; the untrained ``V`` is ``u``; ``z`` is
    the gene's part plus ``l_g . h``; a gene without a vector has a zero ``V``; the
    pair read is the block read."""
    torch.manual_seed(0)
    sources = {"text": (torch.randn(GENES, 5), torch.ones(GENES, dtype=torch.bool))}
    built = GeneLineModel(
        sources, expression_dim=EXPRESSION, cell_dim=CELL, hidden=16, head_hidden=16,
        head="linear", gene_context_inputs={}, context_inputs={}, gene_in_line={},
        line_input="model", pair_in_line=0, fusion="loading", cell_readout=(16, 4),
        cell_token_zero_start=False,
    )  # fmt: skip
    rows = built.gene_vectors()
    assert rows.shape == (GENES + 1, 2 * WIDTH) and not rows[-1].any()
    expression, cells, mask = inputs(lines=3, cells=1)
    line = built.tokens(expression, cells, mask, prior=torch.ones(3, 1))
    u = rows[:-1, :WIDTH]
    assert torch.equal(built.embed(rows[:-1], line), u.expand(3, -1, -1))
    torch.nn.init.normal_(built.loading, std=0.5)
    rows = built.gene_vectors()
    v = built.embed(rows[:-1], line)
    state = line.cells[:, 0]  # one subgroup: the state of the line
    assert torch.allclose(v, u + built.loading * state[:, None, :], atol=1e-5)
    z = built.dependency(rows[:-1], line)
    assert torch.allclose(z, u.sum(-1) + state @ built.loading.T, atol=1e-4)
    a, b = torch.tensor([0, 1, -1]), torch.tensor([4, 5, 6])
    v_a, v_b, _ = built.gene_pair(rows[a], rows[b], line.one(1))
    assert not v_a[2].any() and torch.allclose(v_b, v[1, b], atol=1e-5)
    flag = torch.tensor([1.0, 0.0, 1.0])
    one = built.pair(rows[a], rows[b], flag, line.one(1))
    other = built.pair(rows[b], rows[a], flag, line.one(1))
    assert torch.allclose(one, other, atol=1e-5)
    assert any(p is built.loading for p in built.backbone())


def test_the_decoupled_head_starts_as_the_linear_head_and_has_two_parts():
    """SL protocol §16: the untrained head in two parts is the linear head; on the
    reference input the score is the first part; two lines differ by the line part,
    which reads its own weights."""
    linear, built = model(head="linear"), model(head="decoupled")
    for name, value in linear.state_dict().items():  # no layer starts another way
        assert torch.equal(value, built.state_dict()[name]), name
    expression, cells, mask = inputs()
    block = built.tokens(expression, cells, mask)
    reference = built.tokens(torch.zeros(1, EXPRESSION)).one(0)
    one, two = (block.one(i)._replace(reference=reference) for i in (0, 1))
    u = built.gene_vectors()
    a, b = u[:4], u[4:8]
    flag = torch.tensor([True, False, True, False])
    with torch.no_grad():
        start = built.pair(a, b, flag, one)
        assert torch.allclose(start, linear.pair(a, b, flag, block.one(0)), atol=1e-6)
        torch.nn.init.normal_(built.head[1].weight, std=0.5)
        assert not torch.allclose(built.pair(a, b, flag, one), start, atol=1e-3)
        assert torch.allclose(
            built.pair(a, b, flag, one), built.pair(b, a, flag, one), atol=1e-6
        )
        # the reference input: the linear head's score there, whatever w_d holds
        own = reference._replace(reference=reference)
        assert torch.allclose(
            built.pair(a, b, flag, own), linear.pair(a, b, flag, reference), atol=1e-6
        )

        def phi(line: Line) -> torch.Tensor:
            v_a, v_b, _ = built.gene_pair(a, b, line)
            return torch.cat([v_a + v_b, v_a * v_b], dim=-1)

        gap = built.pair(a, b, flag, one) - built.pair(a, b, flag, two)
        assert torch.allclose(
            gap, (phi(one) - phi(two)) @ built.head[1].weight[0], atol=1e-5
        )
    # that difference trains the line part and the embeddings, not the first part
    (built.pair(a, b, flag, one) - built.pair(a, b, flag, two)).sum().backward()
    assert built.head[0].weight.grad is None or not built.head[0].weight.grad.any()
    assert built.head[1].weight.grad.any()
    with pytest.raises(ValueError, match="reference"):
        built.pair(a, b, flag, block.one(0))


def test_the_pair_feature_term_starts_at_zero_and_needs_its_features():
    built, plain = model(head="linear", pair_features=True), model(head="linear")
    expression, cells, mask = inputs()
    line = built.tokens(expression, cells, mask).one(0)
    u = built.gene_vectors()
    a, b, flag = u[:4], u[4:8], torch.ones(4, dtype=torch.bool)
    features = torch.randn(4, PAIR_WIDTH)
    with torch.no_grad():
        start = built.pair(a, b, flag, line, features=features)
        assert torch.allclose(start, plain.pair(a, b, flag, line), atol=1e-6)
        torch.nn.init.normal_(built.pair_term.weight, std=0.5)
        assert torch.allclose(
            built.pair(a, b, flag, line, features=features),
            start + features @ built.pair_term.weight[0], atol=1e-5,
        )  # fmt: skip
    assert any(p is built.pair_term.weight for p in built.head_parameters())
    with pytest.raises(ValueError, match="pair features"):
        built.pair(a, b, flag, line)
    with pytest.raises(ValueError, match="pair features"):
        plain.pair(a, b, flag, line, features=features)


@pytest.mark.parametrize("head", CENTERED)
def test_the_centered_head_starts_as_the_linear_head_and_is_symmetric(head):
    """SL protocol §17: the centred head shares every initial weight with the linear
    head, starts with ``r = 0`` equal to it, is symmetric in (A, B) with random
    ``r``, and returns ``s_pair`` on a block."""
    linear, built = model(head="linear"), model(head=head)
    for name, value in linear.state_dict().items():
        assert torch.equal(value, built.state_dict()[name]), name
    assert not built.head[1].weight.any()
    expression, cells, mask = inputs()
    block = built.tokens(expression, cells, mask)
    one = block.one(0)._replace(reference=block)
    u = built.gene_vectors()
    a, b = u[:4], u[4:8]
    flag = torch.tensor([True, False, True, False])
    with torch.no_grad():
        start = built.pair(a, b, flag, one)
        assert torch.allclose(start, linear.pair(a, b, flag, block.one(0)), atol=1e-6)
        torch.nn.init.normal_(built.head[1].weight, std=0.5)
        moved = built.pair(a, b, flag, one)
        assert not torch.allclose(moved, start, atol=1e-3)
        assert torch.allclose(moved, built.pair(b, a, flag, one), atol=1e-5)
        per_line = torch.stack([
            built.pair(a, b, flag, block.one(i)._replace(reference=block))
            for i in range(len(expression))
        ])
        assert torch.allclose(
            per_line.mean(0), built.pair(a, b, flag, block), atol=1e-5
        )
    with pytest.raises(ValueError, match="reference"):
        built.pair(a, b, flag, block.one(0))
