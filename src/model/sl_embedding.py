"""The gene-knowledge, cell-set model (SL protocol §5): a gene vector from frozen gene
sources plus a free deviation, a line as its basal mean token plus a set of basal cell
tokens (one from each cell's frozen embedding), a reading in which each gene weights the
line's cells in its own way, and a pair head on the gene-in-line embeddings.

    u_g      = sum over sources of P_s(k_gs) + r_g
    alpha_g  = softmax over the line's cells i of q(u_g) . t_i / sqrt(width)
    h_g(c)   = t_0 + sum_i alpha_gi t_i          (t_0: the basal mean token)
    V(g, c)  = u_g * h_g(c)                      z(g, c) = sum_k V_k(g, c)
    s(c, A, B) = head([V_A + V_B ; |V_A - V_B| ; V_A * V_B ;
                       u_A * u_B * sum_i w_i t_i^2 ; combinatorial])
    w_i      ~ alpha_Ai alpha_Bi, normalised over the cells
    e_g      = sum over gene-in-line sources n of E_n(x_g[n])
    l(c, A, B) = line_head([phi(c, A, B) ; e_A + e_B ; |e_A - e_B| ; e_A * e_B ;
                            p(c, A, B)])

``phi`` is the input of the pair head (``features``). The line term ``l`` reads the
gene-in-line features ``x_g`` of the two genes in the line; the line head ends in a
zero layer, so the untrained line term is 0. With ``line_input="genes"`` the line head
reads no line token and no free deviation: ``phi`` is replaced by
``[u0_A + u0_B ; |u0_A - u0_B| ; u0_A * u0_B ; combinatorial]``, where ``u0_g`` is the
gene encoder's output without ``r_g`` (``source_vectors``). Then the line term can
change with the line only through the gene-in-line features. ``p`` holds the
pair-in-line features (``pair_in_line``; none when the model is built without them):
what the line holds for the pair, not for each gene alone.

The pair head has one of eight forms (``HEADS``; ``head`` above is ``full``):

    linear          w . [V_A + V_B ; V_A * V_B ; combinatorial]
    factorization   w . [V_A + V_B ; P V_A * P V_B ; combinatorial]
    mlp             MLP([V_A + V_B ; V_A * V_B ; combinatorial])
    set             MLP([g(V_A) + g(V_B) ; combinatorial]),  g one layer
    decoupled       w_p . [phi2(Vr_A, Vr_B) ; combinatorial]
                    + w_d . (phi2(V_A, V_B) - phi2(Vr_A, Vr_B)),
                    phi2(x, y) = [x + y ; x * y]
    centered        w . [phi(V_A, V_B) ; combinatorial] + b
                    + r . (phi2(V_A, V_B) - centre(A, B))
    centered_detached   the same score, with (phi2(V_A, V_B) - centre(A, B)) detached

The ``decoupled`` head has two parts, each with its own weights (SL protocol §16).
``Vr_g`` is ``V`` of the gene on the reference input (``Line.reference``: the fit
lines' mean expression, no cells, no context input), so it is the same in every line:

    s        = s_prior(A, B) + ds(A, B, c)
    s_prior  = w_p . [phi2(Vr_A, Vr_B) ; combinatorial]     the linear head on Vr
    ds       = w_d . (phi2(V_A, V_B) - phi2(Vr_A, Vr_B))

``w_d`` starts as a copy of ``w_p``, so the untrained head is the linear head. ``ds``
is zero on the reference input at every state of its weights: the score on that
input is ``s_prior``. The difference of the scores of one pair in two lines is the
difference of ``ds``, so a loss on that difference does not reach ``w_p``. (With the
subgroup readout, the two spread terms of the line keep the linear head's weights;
they are zero on the reference input.)
With ``pair_features`` the score adds ``w_x . x``, ``x`` the pair features of the line
that ``pair`` is given (``pair_in_line``, as a difference from the reference input);
``w_x`` starts at zero.

The ``centered`` head adds a centred line-deviation term to the ``linear`` head (SL
protocol §17). ``centre(A, B)`` is the mean over the training lines ``R``
(``Line.reference``, a block of lines) of ``phi2(V_A(r), V_B(r))``:

    s        = w . [phi(V_A, V_B) ; combinatorial] + b
               + r . (phi2(V_A, V_B) - centre(A, B))
    s_pair   = w . [centre(A, B) ; combinatorial] + b

``r`` starts at zero, so the untrained head is the linear head. For every pair at every
state of the weights, the mean of ``s`` over ``R`` equals ``s_pair``, which
``head_score`` returns when ``line`` is a block. With ``centered_detached`` the ``r``
term detaches ``phi2(V_A, V_B) - centre(A, B)``, so it trains ``r`` alone and gives no
gradient to the backbone.

Two kinds of input widen what the model reads of a line. Every one enters through a zero
layer, so the untrained model is the model without it.

A context input ``x(c)`` (a vector of the line, the last value its presence flag) enters
in ``tokens`` by its merge layer (``CONTEXT_MERGES``):

    token       t_0 + T(x)
    film        (1 + gamma(x)) * h_g(c) + beta(x)
    attention   T(x) is one more token of the softmax over the line's cells
    gate        t_0 + sigmoid(G[t_0 ; x]) * T(x)
    head_film   (1 + gamma(x)) * a + beta(x), a the pair head's first-layer output
                (linear: its input; factorization: P V_A and P V_B)

A gene-level context input ``x(c, g)`` (a value of the gene in the line) enters the
basal state the gene reads (``GENE_MERGES``): ``add``, ``h_g(c) + E(x)``; ``scale``,
``h_g(c) * (1 + E(x))``.

With ``cell_readout`` the cells of a line are its soft subgroups: centroids ``c_k`` with
weights ``pi_k`` that sum to 1 (``Line.prior``). The readout keeps their spread, with
the linear head only (SL protocol §8):

    t_k      = T(c_k)         T: RMSNorm, one hidden layer, a zero last layer
    a_g      = the cells' part by attention in ``heads`` parts of the width, each
               with its own weights, softmax_k(q(u_g) . t_k + log pi_k)
    mu       = sum_k pi_k t_k     v = sum_k pi_k (t_k - mu)^2     x = max_k t_k - mu
    h_g(c)   = t_0 + a_g + S([v ; x])           S: linear, no bias
    s(c, A, B) = w . [V_A + V_B ; V_A * V_B ; u_A * u_B * v ;
                      max_k (u_A * t_k)(u_B * t_k) - (u_A * mu)(u_B * mu) ;
                      combinatorial]

``u_A * u_B * v`` is the covariance, across the subgroups, of the two genes' embeddings
in a subgroup. With one subgroup ``a_g = t_1`` and every spread term is 0: the model
reads the mean cell embedding.

``V(g, c)`` is ``fuse(u_g, h_g(c))``, in one of six forms (``FUSIONS``; SL protocol
§9). ``z`` is the sum of ``V`` in each form, and a zero ``u`` (no gene) gives a zero
``V``:

    hadamard     u * h                                     (the form of the lines above)
    concat_mlp   MLP([u ; h]), one hidden layer, a zero last layer
    film         (1 + gamma(h)) * u + beta(h)
    adaln_zero   u + alpha(h) * FFN((1 + gamma(h)) * LN(u) + beta(h))
    bilinear     W_o((P_u u) * (P_h h))
    adapter      u + W_up(GELU(W_down([u ; h]))), a zero W_up
    gated        u + W_up(GELU(W_u u) * (W_h h)), a zero W_up, no bias in W_h and W_up
    loading      u + l_g * h, l_g a free vector of each gene, zero at the start

The ``gated`` form keeps ``u`` as the ``adapter`` does, and the term it adds is 0 for
a zero ``h`` at every state of its weights: that term can hold nothing of the gene
alone, and it is a product with the basal state (SL protocol §15). A zero ``h`` and a
zero ``W_up`` together give no gradient to either, so this form needs a token map
that does not start at zero (``cell_token_zero_start: false``); a line that reads the
basal mean token alone, whose map ends in a zero layer, never trains through it.

The ``loading`` form gives each gene its own weights on the basal state: ``z`` is the
sum of ``u`` (the gene's part) plus ``l_g . h`` (the part of the line), a regression
of the line part of GeneEffect on the state with a coefficient vector for each gene,
as a ridge has. The other forms make those coefficients from ``u`` by layers that
every gene shares. ``gene_vectors`` holds ``l_g`` after ``u`` in each gene's row, and
``embed``, ``gene_pair`` and ``pair`` take that row. It needs a state at the start
for the same reason as ``gated``, no line term and no attention form of the knowledge
context (they hold their own values in that row).

With ``mean_fusion`` a line that reads its basal mean token alone (a line without
cells) has a fusion of its own, in one of the same forms, and a line with cells keeps
``fusion``: each basal input of a model in which a line reads one of the two has its
fusion (SL protocol §13). ``read`` gives ``u_g(c)`` beside ``V``: ``V - u_g(c)`` is the
part of ``V`` that the line gives.

With ``state_norm`` the fusion reads ``N(h_g(c))``, an RMSNorm with ``eps = 1``:
``h / sqrt(mean(h^2) + 1)`` times a gain. It is ``h`` near zero, so the untrained
model does not change, and its RMS is at most the gain. Without it nothing limits
``h``: a large ``h`` puts every hidden unit of the ``adapter`` at a GELU output of 0,
and that line's ``V`` then holds no part of the line and gets no gradient to leave
that state (SL protocol §13).

``gamma``, ``beta`` and ``alpha`` are linear without a bias, and not zero layers: the
token maps end in a zero layer, so the untrained ``h`` is 0 and they give 0; a zero
layer on a zero input would not train. Thus ``film``, ``adaln_zero`` and ``adapter``
start at ``V = u`` and the untrained ``z`` is the sum of ``u``, not 0: stage one
starts from a higher loss with them (SL protocol §12).

A knowledge context (``knowledge``; SL protocol §11) is a context input ``x(c)`` that
changes the gene vector and not the basal state. ``e(c) = T(x(c))`` is the context
token and ``p_gs`` are the knowledge tokens of a gene, the terms of ``u_g``
(``KNOWLEDGE_FORMS``):

    u_g(c)   = u_g + D_g(c)          V(g, c) = fuse(u_g(c), h_g(c))
    adapter          D = A([u_g ; e]) - A([u_g ; 0]),  A as the ``adapter`` fusion
    bilinear         D = W_o((P_u u_g) * (P_e e))
    attention        D = O(the change of the context token that the gene's knowledge
                     tokens cause in one block; ``ContextRead``)
    pair_attention   s(c, A, B) = head(...) + w . (the change of the context token
                     that the knowledge tokens of A and of B cause in the same block)

The cells' weights keep the query on ``u_g``, so ``h_g(c)`` does not change. ``W_up``,
``W_o``, ``O`` and ``w`` are zero layers, so the untrained model is the model without
the form; ``T`` is not one. A line without the input (a presence flag of 0), a ``Line``
without ``context`` and a gene without a vector have ``D = 0`` and no pair term. A
change of ``u_g`` that is the same for every gene (FiLM, an added token) is not a
form: with the Hadamard fusion it is the ``film`` and ``head_film`` merges above. With
the two attention forms ``gene_vectors`` holds each gene's vector and then its
knowledge tokens (width x (1 + sources)); ``embed``, ``gene_pair`` and ``pair`` take
that row.

``z`` is the scaled GeneEffect stage one trains on; the pair head reads ``V`` and the
basal cell tokens, never ``z``. The cells' weights are normalised over the cells alone,
so neither their order nor their number changes the output, and a line without cells
reads ``h = t_0``. The token projections end in a zero layer, so the untrained model
predicts ``z = 0`` (the one centre of every gene) with the ``hadamard``, ``concat_mlp``
and ``bilinear`` fusions. ``input_norm`` puts an RMSNorm before the basal mean token
map and before the context token map (on the values, not on the presence flag), as the
cell token map has."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.model.stage_one import VIABILITY_WIDTH, GeneEncoder

WIDTH = VIABILITY_WIDTH


#: The width of ``pair_in_line``.
PAIR_WIDTH = 12
#: The forms of the pair head.
HEADS = ("full", "linear", "factorization", "mlp", "set", "decoupled",
         "centered", "centered_detached")  # fmt: skip
#: The centred forms of the pair head.
CENTERED = ("centered", "centered_detached")
#: How a context input and a gene-level context input enter (the module docstring).
CONTEXT_MERGES = ("token", "film", "attention", "gate", "head_film")
GENE_MERGES = ("add", "scale")
#: How a gene vector and the basal state it reads are fused (the module docstring).
FUSIONS = ("hadamard", "concat_mlp", "film", "adaln_zero", "bilinear", "adapter",
           "gated", "loading")  # fmt: skip
#: The hidden width and the rank of the fusion layers; the adapter's bottleneck.
FUSION_HIDDEN, ADAPTER_WIDTH = 2 * WIDTH, WIDTH // 2
#: How a knowledge context changes a gene vector or the pair score (the module
#: docstring); the forms that read a gene's knowledge tokens.
KNOWLEDGE_FORMS = ("adapter", "bilinear", "attention", "pair_attention")
TOKEN_FORMS = ("attention", "pair_attention")


class Line(NamedTuple):
    """What the model reads of one line (``GeneLineModel.tokens``), or of a block of
    lines (one more leading dimension): the ``mean`` token (width,), the ``cells``
    tokens (k, width) and their ``mask`` (k,); ``scale`` (width,), the FiLM scale of the
    cells' part of the basal state (its shift is in ``mean``); ``head`` (2, n), the FiLM
    scale minus one and shift of the pair head; ``genes``, each gene-level context
    input's table of the line (genes + 1, width; the last row is "no gene");
    ``prior`` (k,), the weights of the cells when they are soft subgroups (0 at a
    pad); ``context`` (width + 1,), the context token of the knowledge context and its
    presence flag (None: the line reads no knowledge context); ``reference``, the
    ``Line`` of the reference input, which the ``decoupled`` head reads, or a block
    ``Line`` of the training lines (leading dimension: lines) for a centred head
    (``one`` and ``block`` do not keep it)."""

    mean: Tensor
    cells: Tensor | None = None
    mask: Tensor | None = None
    scale: Tensor | None = None
    head: Tensor | None = None
    genes: Mapping[str, Tensor] | None = None
    prior: Tensor | None = None
    context: Tensor | None = None
    reference: Line | None = None

    def of(self, index: Tensor) -> dict[str, Tensor]:
        """The gene-level context inputs of the genes at ``index``."""
        return {n: t[..., index, :].float() for n, t in (self.genes or {}).items()}

    def one(self, i: int) -> Line:
        """Line ``i`` of a block."""
        return Line(
            *(None if t is None else t[i] for t in self[:5]),
            None if self.genes is None else {n: t[i] for n, t in self.genes.items()},
            None if self.prior is None else self.prior[i],
            None if self.context is None else self.context[i],
        )

    def block(self) -> Line:
        """A block of this one line."""
        return Line(
            *(None if t is None else t[None] for t in self[:5]),
            None if self.genes is None else {n: t[None] for n, t in self.genes.items()},
            None if self.prior is None else self.prior[None],
            None if self.context is None else self.context[None],
        )


def pair_in_line(
    a: Tensor,
    b: Tensor,
    combinatorial: Tensor,
    value: Tensor,
    silenced: Tensor,
    present: Tensor,
    z: Tensor,
    paralogs: Tensor,
    partners: Tensor,
    member: Tensor,
) -> Tensor:
    """The pair-in-line features (rows, ``PAIR_WIDTH``) of rows (A, B) of one line.
    ``a``, ``b``: gene positions (-1: no gene). Per gene of the line, each (genes +
    1,) with a last row of zeros for "no gene": its expression ``value``, its
    ``silenced`` flag (0 or 1), whether the line has the value (``present``, bool)
    and its predicted dependency ``z``. ``paralogs`` and ``partners`` (genes + 1, k)
    list each gene's paralogs and its partners (paralogs and complex co-members),
    padded with the last row's position; ``member`` (genes + 1, genes + 1, bool) is
    the partner relation, the same in both directions.

    Columns: the largest and the mean expression of each gene's paralogs other than
    the pair's other gene, as the sum and the absolute difference over the two genes
    (0-3); the number of the two genes with such a paralog (4); over the partners
    that A and B share: mean expression, share silenced, mean predicted dependency,
    and whether there is one (5-8); silenced(A) z(B) + silenced(B) z(A) (9); for an
    anchor row (A is the anchor): silenced(A) z(B) and z(B) (10-11). A paralog or
    partner counts only where the line has its value. The same for (A, B) and
    (B, A) on a combinatorial row."""

    def rest(gene: Tensor, other: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        at = paralogs[gene]
        ok = present[at] & (at != other[:, None]) & (at != gene[:, None])
        values = value[at]
        most = values.masked_fill(~ok, -torch.inf).amax(dim=1)
        some = ok.any(dim=1)
        mean = (values * ok).sum(dim=1) / ok.sum(dim=1).clamp(min=1)
        return torch.where(some, most, 0.0), mean, some.to(values.dtype)

    most_a, mean_a, some_a = rest(a, b)
    most_b, mean_b, some_b = rest(b, a)
    at = partners[a]
    shared = member[b[:, None], at] & present[at]
    count = shared.sum(dim=1).clamp(min=1)

    def over(values: Tensor) -> Tensor:
        return (values[at] * shared).sum(dim=1) / count

    anchor = 1.0 - combinatorial.to(value.dtype)
    return torch.stack(
        [most_a + most_b, (most_a - most_b).abs(), mean_a + mean_b,
         (mean_a - mean_b).abs(), some_a + some_b, over(value), over(silenced),
         over(z), shared.any(dim=1).to(value.dtype),
         silenced[a] * z[b] + silenced[b] * z[a], anchor * silenced[a] * z[b],
         anchor * z[b]],
        dim=1,
    )  # fmt: skip


def _zero_last(module: nn.Sequential) -> nn.Sequential:
    nn.init.zeros_(module[-1].weight)
    nn.init.zeros_(module[-1].bias)
    return module


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    """The basal mean token's form: one hidden layer and a zero last layer."""
    return _zero_last(
        nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))
    )


def _fusion(form: str) -> nn.ModuleDict:
    """The layers of the fusion ``form`` (none for ``hadamard``)."""

    def plain(inputs: int, outputs: int) -> nn.Linear:
        return nn.Linear(inputs, outputs, bias=False)

    if form == "concat_mlp":
        return nn.ModuleDict({"mlp": _mlp(2 * WIDTH, FUSION_HIDDEN, WIDTH)})
    if form == "film":
        return nn.ModuleDict(
            {"scale": plain(WIDTH, WIDTH), "shift": plain(WIDTH, WIDTH)}
        )
    if form == "adaln_zero":
        return nn.ModuleDict({
            "scale": plain(WIDTH, WIDTH), "shift": plain(WIDTH, WIDTH),
            "gate": plain(WIDTH, WIDTH),
            "norm": nn.LayerNorm(WIDTH, elementwise_affine=False),
            "ffn": nn.Sequential(nn.Linear(WIDTH, FUSION_HIDDEN), nn.GELU(),
                                 nn.Linear(FUSION_HIDDEN, WIDTH)),
        })  # fmt: skip
    if form == "bilinear":
        return nn.ModuleDict({
            "gene": plain(WIDTH, FUSION_HIDDEN), "state": plain(WIDTH, FUSION_HIDDEN),
            "out": plain(FUSION_HIDDEN, WIDTH),
        })  # fmt: skip
    if form == "adapter":
        return nn.ModuleDict({"adapter": _mlp(2 * WIDTH, ADAPTER_WIDTH, WIDTH)})
    if form == "gated":
        layers = nn.ModuleDict({
            "gene": nn.Linear(WIDTH, FUSION_HIDDEN),
            "state": plain(WIDTH, FUSION_HIDDEN), "out": plain(FUSION_HIDDEN, WIDTH),
        })  # fmt: skip
        nn.init.zeros_(layers["out"].weight)
        return layers
    if form in ("hadamard", "loading"):
        return nn.ModuleDict()
    raise ValueError(f"fusion: one of {FUSIONS}, not {form!r}")


class ContextRead(nn.Module):
    """One pre-norm block in which the context token reads a set of knowledge tokens
    (the form of PIE's ``TransformerBlock``: RMSNorm, attention without a bias in
    ``heads`` parts, a feed-forward of twice the width). Only the context token's
    output is read, so only its query is computed. The result is what the knowledge
    tokens cause: the block's change of the context token minus its change when the
    token reads itself alone. Thus a function of the context alone (the same change
    for every gene; one constant in a line for a pair term) is not in it, and a row
    without a token gives 0. ``kinds``: the type embeddings, 0 for the context token
    and one for each gene source."""

    def __init__(self, kinds: int, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.kind = nn.Parameter(torch.randn(kinds, WIDTH) * 0.02)
        self.norm, self.norm_ff = nn.RMSNorm(WIDTH), nn.RMSNorm(WIDTH)
        self.q, self.k, self.v, self.out = (
            nn.Linear(WIDTH, WIDTH, bias=False) for _ in range(4)
        )
        self.ff = nn.Sequential(
            nn.Linear(WIDTH, 2 * WIDTH, bias=False), nn.GELU(),
            nn.Linear(2 * WIDTH, WIDTH, bias=False),
        )  # fmt: skip

    def forward(self, context: Tensor, tokens: Tensor, kinds: Tensor) -> Tensor:
        """The change of the ``context`` token (rows, width) that ``tokens`` (rows,
        n, width; a zero token is absent) of the kinds ``kinds`` (n,) cause: the
        token reads itself and them, minus the token reads itself alone. The order
        of the tokens does not change it."""
        start = context + self.kind[0]
        keys = torch.cat([start.unsqueeze(1), tokens + self.kind[kinds]], dim=1)
        mask = torch.cat(
            [tokens.new_ones(len(tokens), 1, dtype=torch.bool), tokens.ne(0).any(-1)],
            dim=1,
        )
        keys = self.norm(keys)

        def parts(t: Tensor) -> Tensor:  # (rows, n, width) -> (rows, heads, n, part)
            return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        read = F.scaled_dot_product_attention(
            parts(self.q(keys[:, :1])), parts(self.k(keys)), parts(self.v(keys)),
            attn_mask=mask[:, None, None, :],
        )  # fmt: skip

        def change(read: Tensor) -> Tensor:
            x = self.out(read)
            return x + self.ff(self.norm_ff(start + x))

        # one key has the weight 1: alone, the token reads its own value
        alone = self.v(keys[:, 0])
        return change(read.transpose(1, 2).flatten(-2).squeeze(1)) - change(alone)


def _knowledge(form: str, sources: int) -> nn.ModuleDict:
    """The layers of the knowledge form ``form``; each ends in a zero layer."""
    if form == "adapter":
        return nn.ModuleDict({"adapter": _mlp(2 * WIDTH, ADAPTER_WIDTH, WIDTH)})
    if form == "bilinear":
        layers = _fusion("bilinear")
    elif form in TOKEN_FORMS:
        out = nn.Linear(WIDTH, WIDTH if form == "attention" else 1, bias=False)
        layers = nn.ModuleDict({"read": ContextRead(1 + sources), "out": out})
    else:
        raise ValueError(f"knowledge form: one of {KNOWLEDGE_FORMS}, not {form!r}")
    nn.init.zeros_(layers["out"].weight)
    return layers


def _zero_term(inputs: int) -> nn.Linear:
    """A linear term without a bias that starts at zero. It takes no random draw,
    so every other layer of the model starts as in the model without it."""
    layer = nn.utils.skip_init(nn.Linear, inputs, 1, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


def _head(form: str, hidden: int, pair: int) -> nn.Sequential:
    """The layers of the pair head ``form``, in the order ``GeneLineModel.pair`` calls
    them. ``pair``: the width of the ``linear`` and ``mlp`` heads' input."""
    if form == "full":
        return nn.Sequential(
            nn.Linear(4 * WIDTH + 1, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
    if form == "mlp":
        return nn.Sequential(nn.Linear(pair, hidden), nn.GELU(), nn.Linear(hidden, 1))
    if form == "linear":
        return nn.Sequential(nn.Linear(pair, 1))
    if form == "decoupled":
        # w_d: a copy of w_p on the sum and the product
        prior, part = nn.Linear(pair, 1), _zero_term(2 * WIDTH)
        with torch.no_grad():
            part.weight.copy_(prior.weight[:, : 2 * WIDTH])
        return nn.Sequential(prior, part)
    if form in CENTERED:
        return nn.Sequential(nn.Linear(pair, 1), _zero_term(2 * WIDTH))
    if form == "factorization":
        return nn.Sequential(
            nn.Linear(WIDTH, hidden, bias=False), nn.Linear(WIDTH + hidden + 1, 1)
        )
    if form == "set":
        return nn.Sequential(
            nn.Linear(WIDTH, hidden), nn.GELU(),
            nn.Linear(hidden + 1, hidden), nn.GELU(), nn.Linear(hidden, 1),
        )  # fmt: skip
    raise ValueError(f"head: one of {HEADS}, not {form!r}")


class GeneLineModel(nn.Module):
    """``sources`` maps a gene source to its vectors (genes x dim, zero where absent)
    and presence (genes,), on the model's gene axis; they are fixed inputs, kept as
    buffers outside the checkpoint. ``head``: the form of the pair head (``HEADS``).
    ``gene_context_inputs`` and ``context_inputs`` map an input's name to its width and
    its merge layer (``GENE_MERGES``, ``CONTEXT_MERGES``). ``pair_in_line``: the width
    of the pair-in-line features the line head reads (0 for none). ``cell_readout``:
    None, or the hidden width of the cell token map and the number of attention heads
    of the subgroup readout (the module docstring). ``fusion``: the form of the fusion
    of a gene vector with the basal state (``FUSIONS``). ``knowledge``: None, or the
    form of the knowledge context (``KNOWLEDGE_FORMS``) and the width of its input
    (None: no input, the context token is the block's own type embedding, the same in
    every line; a trained control of the two attention forms). ``input_norm``: an
    RMSNorm before the basal mean token map and the context token map.
    ``mean_fusion``: None, or the form of the fusion of a line without cells
    (``FUSIONS``; a line with cells keeps ``fusion``). ``state_norm``: the fusion
    reads the basal state through an RMSNorm with ``eps = 1``.
    ``cell_token_zero_start``: the cell token map ends in a zero layer (false: the
    layer keeps its start weights, so the untrained basal state of a line with cells
    is not 0 and its first gradients change with the line). ``pair_features``: the
    score adds a linear term on the pair features that ``pair`` is given."""

    def __init__(
        self,
        sources: Mapping[str, tuple[Tensor, Tensor]],
        expression_dim: int,
        cell_dim: int,
        hidden: int,
        head_hidden: int,
        head: str,
        gene_context_inputs: Mapping[str, tuple[int, str]],
        context_inputs: Mapping[str, tuple[int, str]],
        gene_in_line: Mapping[str, int],
        line_input: str,
        pair_in_line: int,
        cell_readout: tuple[int, int] | None = None,
        fusion: str = "hadamard",
        knowledge: tuple[str, int | None] | None = None,
        input_norm: bool = False,
        mean_fusion: str | None = None,
        state_norm: bool = False,
        cell_token_zero_start: bool = True,
        pair_features: bool = False,
    ) -> None:
        super().__init__()
        self.fusion_form = fusion
        self.fusion = _fusion(fusion)
        self.subgroups = cell_readout is not None
        cell_hidden, self.cell_heads = cell_readout or (None, 1)
        if self.subgroups and (
            head not in ("linear", "decoupled", *CENTERED)
            or WIDTH % self.cell_heads
            or any(merge == "attention" for _, merge in context_inputs.values())
        ):
            raise ValueError(
                "cell_readout: the linear, decoupled or centred head, a number of "
                f"heads that divides {WIDTH}, and no context input with the attention "
                "merge"
            )
        if line_input not in ("model", "genes"):
            raise ValueError(f"line_input: model or genes, not {line_input!r}")
        for name, (_, merge) in gene_context_inputs.items():
            if merge not in GENE_MERGES:
                raise ValueError(f"{name}: merge one of {GENE_MERGES}, not {merge!r}")
        for name, (_, merge) in context_inputs.items():
            if merge not in CONTEXT_MERGES:
                raise ValueError(
                    f"{name}: merge one of {CONTEXT_MERGES}, not {merge!r}"
                )
        self.line_input = line_input
        self.head_form = head
        self.source_names = tuple(sources)
        for name, (vectors, present) in sources.items():
            self.register_buffer(f"vectors_{name}", vectors.float(), persistent=False)
            self.register_buffer(f"present_{name}", present.bool(), persistent=False)
        genes = len(next(iter(sources.values()))[0])
        self.gene_encoder = GeneEncoder(
            {name: vectors.shape[1] for name, (vectors, _) in sources.items()}, WIDTH
        )
        # r_g: zero at the start, pulled back to zero by weight decay
        self.deviation = nn.Parameter(torch.zeros(genes, WIDTH))
        # l_g of the ``loading`` fusion: zero at the start, so the untrained V is u
        self.loading = (
            nn.Parameter(torch.zeros(genes, WIDTH)) if fusion == "loading" else None
        )
        if fusion == "loading" and (knowledge or (None,))[0] in TOKEN_FORMS:
            raise ValueError("the loading fusion: no attention form of the knowledge")
        self.mean_token = _mlp(expression_dim, hidden, WIDTH)
        # without a parameter when off: the checkpoints of the earlier runs load
        self.mean_norm = nn.RMSNorm(expression_dim) if input_norm else nn.Identity()
        self.cell_token = (
            nn.Sequential(nn.RMSNorm(cell_dim), nn.Linear(cell_dim, WIDTH))
            if cell_hidden is None
            else nn.Sequential(
                nn.RMSNorm(cell_dim), nn.Linear(cell_dim, cell_hidden), nn.GELU(),
                nn.Linear(cell_hidden, WIDTH),
            )
        )  # fmt: skip
        if cell_token_zero_start:
            _zero_last(self.cell_token)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        # S: no bias, so a line without spread (one subgroup, or no cell) reads 0
        self.spread = (
            nn.Linear(2 * WIDTH, WIDTH, bias=False) if self.subgroups else None
        )
        # V_A + V_B, V_A * V_B, the two pair spread terms of the subgroup readout, the
        # combinatorial flag
        pair = (4 if self.subgroups else 2) * WIDTH + 1
        self.head = _head(head, head_hidden, pair)
        self.line_head = _zero_last(
            nn.Sequential(
                nn.Linear(
                    (7 if line_input == "model" else 6) * WIDTH + 1 + pair_in_line,
                    head_hidden,
                ),
                nn.GELU(),
                nn.Linear(head_hidden, 1),
            )
        )
        self.in_line = nn.ModuleDict(
            {name: nn.Linear(width, WIDTH) for name, width in gene_in_line.items()}
        )
        self.gene_merge = {
            name: merge for name, (_, merge) in gene_context_inputs.items()
        }
        self.gene_input = nn.ModuleDict(
            {
                name: nn.Linear(width, WIDTH)
                for name, (width, _) in gene_context_inputs.items()
            }
        )
        for layer in self.gene_input.values():
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        # what the head's FiLM scales: the first layer's output; the linear head's input
        filmed = pair if head in ("linear", "decoupled", *CENTERED) else head_hidden
        outputs = {"token": WIDTH, "attention": WIDTH, "gate": WIDTH,
                   "film": 2 * WIDTH, "head_film": 2 * filmed}  # fmt: skip
        # line_token, line_gate and gene_input keep their names: the checkpoints hold
        # them
        self.context_merge = {
            name: merge for name, (_, merge) in context_inputs.items()
        }
        self.line_token = nn.ModuleDict(
            {name: _mlp(width, hidden, outputs[merge])
             for name, (width, merge) in context_inputs.items()}
        )  # fmt: skip
        self.line_gate = nn.ModuleDict(
            {name: nn.Linear(WIDTH + width, WIDTH)
             for name, (width, merge) in context_inputs.items() if merge == "gate"}
        )  # fmt: skip
        # the knowledge context is built last: every layer above starts as in the
        # model without it
        self.knowledge_form, width = knowledge or (None, None)
        if (
            width is None
            and knowledge is not None
            and self.knowledge_form not in (TOKEN_FORMS)
        ):
            raise ValueError("knowledge: only an attention form reads no input")
        self.knowledge = (
            nn.ModuleDict() if knowledge is None
            else _knowledge(self.knowledge_form, len(sources))
        )  # fmt: skip
        self.register_buffer(
            "kinds", torch.arange(1, len(sources) + 1), persistent=False
        )
        # T: linear for the pair-level form, which trains on the SL lines alone
        self.context_token = (
            None if width is None
            else nn.Linear(width, WIDTH) if self.knowledge_form == "pair_attention"
            else nn.Sequential(
                nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, WIDTH)
            )
        )  # fmt: skip
        self.context_norm = (
            nn.RMSNorm(width - 1) if input_norm and width is not None
            else nn.Identity()
        )  # fmt: skip
        # built after every other layer, which thus starts as in the model without it
        self.mean_fusion_form = mean_fusion
        self.mean_fusion = None if mean_fusion is None else _fusion(mean_fusion)
        # eps = 1: the identity near a zero state, a bounded state far from it
        self.state_norm = nn.RMSNorm(WIDTH, eps=1.0) if state_norm else nn.Identity()
        self.pair_term = _zero_term(PAIR_WIDTH) if pair_features else None

    def head_parameters(self) -> list[nn.Parameter]:
        """The parameters of the pair head and of the context inputs that enter it: what
        stage two trains on the frozen stage-one model."""
        return [
            *self.head.parameters(),
            *(p for name, merge in self.context_merge.items() if merge == "head_film"
              for p in self.line_token[name].parameters()),
            *(self.knowledge_parameters()
              if self.knowledge_form == "pair_attention" else []),
            *([] if self.pair_term is None else self.pair_term.parameters()),
        ]  # fmt: skip

    def knowledge_parameters(self) -> list[nn.Parameter]:
        """The parameters of the knowledge context: its token map and its form."""
        token = [] if self.context_token is None else self.context_token.parameters()
        return [*self.context_norm.parameters(), *token, *self.knowledge.parameters()]

    def backbone(self) -> list[nn.Parameter]:
        """Every parameter but those of the pair head (``head_parameters``), the line
        head and the gene-in-line maps: what stage one trains."""
        heads = {id(p) for p in self.head_parameters()}
        heads |= {id(p) for p in self.line_parameters()}
        return [p for p in self.parameters() if id(p) not in heads]

    def basal_parameters(self) -> list[nn.Parameter]:
        """The parameters of the basal read: the two token maps, the norm of the
        basal mean token's input, the cells' query and spread, the norm of the basal
        state and the fusion."""
        modules = [self.mean_token, self.mean_norm, self.cell_token, self.query,
                   self.state_norm, self.fusion]  # fmt: skip
        modules += [m for m in (self.spread, self.mean_fusion) if m is not None]
        return [p for module in modules for p in module.parameters()]

    def line_parameters(self) -> list[nn.Parameter]:
        """The parameters of the line head and the gene-in-line maps."""
        return [*self.line_head.parameters(), *self.in_line.parameters()]

    def gene_vectors(self) -> Tensor:
        """``u`` for every gene, then one zero row: index -1 is a gene without a
        vector (an anchor that is a drug or outside the gene axis). With an attention
        form of the knowledge context, each row also holds the gene's knowledge
        tokens (the module docstring)."""
        u = self.source_vectors()
        u = u + torch.cat([self.deviation, u.new_zeros(1, WIDTH)])
        if self.loading is not None:
            return torch.cat(
                [u, torch.cat([self.loading, u.new_zeros(1, WIDTH)])], dim=-1
            )
        if self.knowledge_form not in TOKEN_FORMS:
            return u
        vectors = {n: getattr(self, f"vectors_{n}") for n in self.source_names}
        present = {n: getattr(self, f"present_{n}") for n in self.source_names}
        tokens = torch.cat(self.gene_encoder.parts(vectors, present), dim=-1)
        return torch.cat(
            [u, torch.cat([tokens, tokens.new_zeros(1, tokens.shape[1])])], dim=-1
        )

    def source_vectors(self) -> Tensor:
        """``u0``, the gene encoder's output without the deviation, for every gene,
        then one zero row."""
        vectors = {n: getattr(self, f"vectors_{n}") for n in self.source_names}
        present = {n: getattr(self, f"present_{n}") for n in self.source_names}
        u = self.gene_encoder(vectors, present)
        return torch.cat([u, u.new_zeros(1, WIDTH)])

    def line_vectors(self) -> Tensor:
        """The gene vectors the line head reads: ``gene_vectors`` for the ``model``
        input, ``source_vectors`` for the ``genes`` input."""
        return (
            self.gene_vectors() if self.line_input == "model" else self.source_vectors()
        )

    def tokens(
        self,
        expression: Tensor,
        cells: Tensor | None = None,
        mask: Tensor | None = None,
        inputs: Mapping[str, Tensor] | None = None,
        keep_mean: Tensor | None = None,
        prior: Tensor | None = None,
        context: Tensor | None = None,
    ) -> Line:
        """A block of lines: ``expression`` (lines, genes), the padded ``cells``
        (lines, k, cell_dim) with their ``mask``, and each context input of ``inputs``
        (lines, width), merged by its layer. A line whose ``keep_mean`` (lines, bool)
        is false has a zero basal mean token and reads its cells alone. ``prior``
        (lines, k): the weights of the cells when they are soft subgroups.
        ``context`` (lines, width): the input of the knowledge context, its last
        value the presence flag (None: the lines read none). ``genes`` of the result
        is not set."""
        mean = self.mean_token(self.mean_norm(expression))
        if keep_mean is not None:
            mean = mean * keep_mean.unsqueeze(-1).to(mean.dtype)
        if cells is not None:
            cells = self.cell_token(cells.float())
        scale = head = None
        for name, merge in self.context_merge.items():
            x = inputs[name].float()
            out = self.line_token[name](x)
            if merge == "token":
                mean = mean + out
            elif merge == "gate":
                gate = torch.sigmoid(self.line_gate[name](torch.cat([mean, x], dim=-1)))
                mean = mean + gate * out
            elif merge == "film":
                gamma, beta = out.chunk(2, dim=-1)
                mean = (1 + gamma) * mean + beta
                scale = 1 + gamma if scale is None else scale * (1 + gamma)
            elif merge == "attention":
                token = out.unsqueeze(1)
                one = torch.ones(len(out), 1, dtype=torch.bool, device=out.device)
                cells = token if cells is None else torch.cat([cells, token], dim=1)
                mask = one if mask is None else torch.cat([mask, one], dim=1)
            else:
                out = out.view(len(out), 2, -1)
                head = out if head is None else head + out
        if self.knowledge_form is not None and self.context_token is None:
            # no input: a zero token (the block adds its type embedding), present
            context = mean.new_zeros(len(mean), WIDTH + 1)
            context[:, -1] = 1.0
        elif context is not None:
            known = context[:, -1:].float()
            context = torch.cat([self.context_norm(context[:, :-1].float()), known], -1)
            context = torch.cat([self.context_token(context), known], dim=-1)
        return Line(mean, cells, mask, scale, head, prior=prior, context=context)

    def weights(self, u: Tensor, cells: Tensor, mask: Tensor) -> Tensor:
        """Each gene's weights over each line's cells, (lines, genes, k); zero for a
        line without cells."""
        logits = torch.einsum("gw,lkw->lgk", self.query(u), cells) / math.sqrt(WIDTH)
        some = mask.any(dim=1)
        safe = mask | ~some[:, None]
        alpha = logits.masked_fill(~safe[:, None, :], -torch.inf).softmax(dim=-1)
        return alpha * some[:, None, None].to(alpha.dtype)

    def subgroup_part(self, u: Tensor, line: Line) -> tuple[Tensor, Tensor, Tensor]:
        """The subgroup readout of a block of lines (the module docstring): the cells'
        part ``a_g + S([v ; x])`` of the basal state that each gene of ``u`` (genes,
        width) reads (lines, genes, width), and ``mu`` and ``v`` of each line (lines,
        width). All are zero for a line without cells."""
        t, mask, heads = line.cells, line.mask, self.cell_heads
        some = mask.any(dim=1)
        pi = line.prior.unsqueeze(-1)
        mu = (pi * t).sum(dim=1)
        off = t - mu.unsqueeze(1)
        v = (pi * off.square()).sum(dim=1)
        x = off.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(dim=1)
        x = torch.where(some.unsqueeze(-1), x, torch.zeros_like(x))
        q = self.query(u).unflatten(-1, (heads, -1))  # (genes, heads, part)
        parts = t.unflatten(-1, (heads, -1))  # (lines, k, heads, part)
        logits = torch.einsum("ghd,lkhd->lghk", q, parts) / math.sqrt(WIDTH // heads)
        logits = logits + line.prior.clamp_min(1e-12).log()[:, None, None, :]
        safe = (mask | ~some[:, None])[:, None, None, :]
        alpha = logits.masked_fill(~safe, -torch.inf).softmax(dim=-1)
        a = torch.einsum("lghk,lkhd->lghd", alpha, parts).flatten(-2)
        a = a * some[:, None, None].to(a.dtype)
        return a + self.spread(torch.cat([v, x], dim=-1)).unsqueeze(1), mu, v

    def fuse(
        self,
        u: Tensor,
        h: Tensor,
        cells: Tensor | None = None,
        loading: Tensor | None = None,
    ) -> Tensor:
        """``V`` of the gene vectors ``u`` and the basal states ``h`` they read, which
        broadcast to one shape (..., width); zero where ``u`` is zero (no gene).
        ``cells`` (bool, it broadcasts to (..., 1)): the lines that read cells (None:
        no line does); with ``mean_fusion`` every other line takes that fusion.
        ``loading``: ``l_g`` of the genes, for the ``loading`` form."""
        v = self._fused(self.fusion, self.fusion_form, u, h, loading)
        if self.mean_fusion is None:
            return v
        own = self._fused(self.mean_fusion, self.mean_fusion_form, u, h, loading)
        return own if cells is None else torch.where(cells, v, own)

    @staticmethod
    def _fused(
        f: nn.ModuleDict, form: str, u: Tensor, h: Tensor, loading: Tensor | None
    ) -> Tensor:
        if form == "hadamard":
            return u * h
        if form == "loading":
            return (u + loading * h) * u.ne(0).any(dim=-1, keepdim=True).to(h.dtype)
        u, h = torch.broadcast_tensors(u, h)
        if form == "concat_mlp":
            v = f["mlp"](torch.cat([u, h], dim=-1))
        elif form == "film":
            v = (1 + f["scale"](h)) * u + f["shift"](h)
        elif form == "adaln_zero":
            inner = (1 + f["scale"](h)) * f["norm"](u) + f["shift"](h)
            v = u + f["gate"](h) * f["ffn"](inner)
        elif form == "bilinear":
            v = f["out"](f["gene"](u) * f["state"](h))
        elif form == "gated":
            v = u + f["out"](F.gelu(f["gene"](u)) * f["state"](h))
        else:
            v = u + f["adapter"](torch.cat([u, h], dim=-1))
        return v * u.ne(0).any(dim=-1, keepdim=True).to(v.dtype)

    def change(self, u: Tensor, tokens: Tensor, context: Tensor | None) -> Tensor:
        """``D``, the change of the gene vectors ``u`` (..., width) by the knowledge
        context ``context`` (..., width + 1; ``Line.context``), which broadcast;
        ``tokens`` (..., sources x width): the genes' knowledge tokens (read by the
        ``attention`` form alone). Zero without a per-gene form, without a context,
        for a line without the input and for a gene without a vector."""
        form, f = self.knowledge_form, self.knowledge
        if context is None or form in (None, "pair_attention"):
            return torch.zeros_like(u)
        shape = torch.broadcast_shapes(u.shape[:-1], context.shape[:-1])
        u = u.expand(*shape, -1)
        e, known = context[..., :-1].expand(*shape, -1), context[..., -1:]
        if form == "adapter":
            none = torch.zeros_like(e)
            out = f["adapter"](torch.cat([u, e], -1)) - f["adapter"](
                torch.cat([u, none], -1)
            )
        elif form == "bilinear":
            out = f["out"](f["gene"](u) * f["state"](e))
        else:
            tokens = tokens.expand(*shape, -1).reshape(-1, len(self.kinds), WIDTH)
            read = f["read"](e.reshape(-1, WIDTH), tokens, self.kinds)
            out = f["out"](read).view(*shape, WIDTH)
        return out * known * u.ne(0).any(dim=-1, keepdim=True).to(out.dtype)

    def _read(self, h: Tensor, x: Mapping[str, Tensor] | None) -> Tensor:
        """The basal state ``h`` (..., width) with the gene-level context inputs ``x``
        (each (..., its width)) of the genes that read it."""
        for name, layer in self.gene_input.items():
            out = layer(x[name])
            h = h * (1 + out) if self.gene_merge[name] == "scale" else h + out
        return h

    def embed(
        self, u: Tensor, line: Line, x: Mapping[str, Tensor] | None = None
    ) -> Tensor:
        """``V`` (lines, genes, width) of the genes ``u`` in a block of lines; ``x``:
        the gene-level context inputs of these genes in these lines (lines, genes, width
        of each)."""
        return self.read(u, line, x)[1]

    def read(
        self,
        u: Tensor,
        line: Line,
        x: Mapping[str, Tensor] | None = None,
        fixed: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """``u_g(c)``, the gene vector the fusion reads (1 or lines, genes, width),
        and ``V`` (``embed``); their difference is the part of ``V`` that the line
        gives. ``fixed``: no gradient into ``u_g(c)``, so the gradient of ``V`` of
        a line without cells reaches only its basal mean token and the fusion."""
        u, tokens = u[..., :WIDTH], u[..., WIDTH:]
        h, cells = line.mean.unsqueeze(1), None
        if line.cells is not None:
            if self.subgroups:
                part = self.subgroup_part(u, line)[0]
            else:
                part = self.weights(u, line.cells, line.mask) @ line.cells
            h = h + (part if line.scale is None else part * line.scale.unsqueeze(1))
            cells = line.mask.any(dim=1)[:, None, None]
        context = None if line.context is None else line.context.unsqueeze(1)
        u = u.unsqueeze(0)
        gene = u + self.change(u, tokens.unsqueeze(0), context)
        if fixed:
            gene = gene.detach()
        return gene, self.fuse(
            gene, self.state_norm(self._read(h, x)), cells, tokens.unsqueeze(0)
        )

    def dependency(
        self, u: Tensor, line: Line, x: Mapping[str, Tensor] | None = None
    ) -> Tensor:
        """``z`` (lines, genes)."""
        return self.embed(u, line, x).sum(-1)

    def gene_pair(
        self,
        u_a: Tensor,
        u_b: Tensor,
        line: Line,
        x_a: Mapping[str, Tensor] | None = None,
        x_b: Mapping[str, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """``V_A``, ``V_B`` and the cell term (each (rows, width)) of rows (A, B) of one
        ``line``: ``u_a``, ``u_b`` (rows, width) and the two genes' gene-level context
        inputs. A zero ``u_a`` gives a zero ``V_A``; without cells the cell term is
        0. With the subgroup readout the cell term is the two pair spread terms (rows,
        2 * width)."""
        u_a, k_a = u_a[..., :WIDTH], u_a[..., WIDTH:]
        u_b, k_b = u_b[..., :WIDTH], u_b[..., WIDTH:]
        h_a = h_b = line.mean.unsqueeze(0)
        cell = u_a.new_zeros(len(u_a), (2 if self.subgroups else 1) * WIDTH)
        cells, mask = line.cells, line.mask
        has = cells is not None and bool(mask.any())
        # the line reads cells: with ``mean_fusion``, the fusion it takes
        some = torch.tensor(has, device=u_a.device)
        if has and self.subgroups:
            scale = 1.0 if line.scale is None else line.scale
            block = line.block()
            part_a, mu, v = self.subgroup_part(u_a, block)
            h_a = h_a + part_a[0] * scale
            h_b = h_b + self.subgroup_part(u_b, block)[0][0] * scale
            both = u_a * u_b
            top = (both.unsqueeze(1) * cells[mask].square()).amax(dim=1)
            cell = torch.cat([both * v[0], top - both * mu[0].square()], dim=-1)
        elif has:
            scale = 1.0 if line.scale is None else line.scale
            alpha_a = self.weights(u_a, cells[None], mask[None])[0]  # (rows, k)
            alpha_b = self.weights(u_b, cells[None], mask[None])[0]
            h_a, h_b = h_a + (alpha_a @ cells) * scale, h_b + (alpha_b @ cells) * scale
            # alpha_A alpha_B normalised over the cells: the query is linear, so it
            # is the softmax of the summed logits (the product itself can underflow
            # to 0 / 0 when the two genes' weights sit on different cells)
            both = self.weights(u_a + u_b, cells[None], mask[None])[0]
            cell = u_a * u_b * (both @ cells.square())
        return (
            self.fuse(
                u_a + self.change(u_a, k_a, line.context),
                self.state_norm(self._read(h_a, x_a)),
                some,
                k_a,
            ),
            self.fuse(
                u_b + self.change(u_b, k_b, line.context),
                self.state_norm(self._read(h_b, x_b)),
                some,
                k_b,
            ),
            cell,
        )

    def features(
        self,
        u_a: Tensor,
        u_b: Tensor,
        combinatorial: Tensor,
        line: Line,
        x_a: Mapping[str, Tensor] | None = None,
        x_b: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        """``phi`` (rows, 4 * width + 1) of rows (A, B) of one line, the input of the
        ``full`` pair head and of the line head: ``gene_pair`` and the
        ``combinatorial`` flag (rows,). The same for (A, B) and (B, A)."""
        v_a, v_b, cell = self.gene_pair(u_a, u_b, line, x_a, x_b)
        return torch.cat(
            [v_a + v_b, (v_a - v_b).abs(), v_a * v_b, cell,
             combinatorial.unsqueeze(-1).to(v_a.dtype)],
            dim=-1,
        )  # fmt: skip

    def pair(
        self,
        u_a: Tensor,
        u_b: Tensor,
        combinatorial: Tensor,
        line: Line,
        x_a: Mapping[str, Tensor] | None = None,
        x_b: Mapping[str, Tensor] | None = None,
        features: Tensor | None = None,
    ) -> Tensor:
        """SL logits (rows,) of rows (A, B) of one line: ``head_score``; with
        ``pair_features``, plus the linear term on ``features`` (rows,
        ``PAIR_WIDTH``), which a model without that term refuses; and, with the
        pair-level knowledge form, its pair term. The same for (A, B) and (B, A)."""
        score = self.head_score(u_a, u_b, combinatorial, line, x_a, x_b)
        if (features is None) != (self.pair_term is None):
            raise ValueError(
                "pair features: a model with pair_features reads them, no other does"
            )
        if features is not None:
            score = score + self.pair_term(features).squeeze(-1)
        if self.knowledge_form != "pair_attention" or line.context is None:
            return score
        tokens = torch.cat([u_a[..., WIDTH:], u_b[..., WIDTH:]], dim=-1)
        read = self.knowledge["read"](
            line.context[:-1].expand(len(tokens), -1),
            tokens.unflatten(-1, (-1, WIDTH)),
            self.kinds.repeat(2),
        )
        return score + line.context[-1] * self.knowledge["out"](read).squeeze(-1)

    def pair_centre(self, u_a: Tensor, u_b: Tensor, block: Line) -> Tensor:
        """``centre(A, B)`` (rows, ``2 * WIDTH``): the mean over the lines of ``block``
        of ``[V_A + V_B ; V_A * V_B]``."""
        v_a, v_b = self.embed(u_a, block), self.embed(u_b, block)
        return torch.cat([(v_a + v_b).mean(0), (v_a * v_b).mean(0)], dim=-1)

    def head_score(
        self,
        u_a: Tensor,
        u_b: Tensor,
        combinatorial: Tensor,
        line: Line,
        x_a: Mapping[str, Tensor] | None = None,
        x_b: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        """The pair head, in its form, on ``gene_pair``."""
        f, form = self.head, self.head_form
        if form in CENTERED and line.mean.dim() == 2:
            centre = self.pair_centre(u_a, u_b, line)
            flag = combinatorial.unsqueeze(-1).to(centre.dtype)
            parts = [centre, flag]
            if self.subgroups:
                parts[1:1] = [centre.new_zeros(len(centre), 2 * WIDTH)]
            return f[0](torch.cat(parts, dim=-1)).squeeze(-1)
        v_a, v_b, cell = self.gene_pair(u_a, u_b, line, x_a, x_b)
        flag = combinatorial.unsqueeze(-1).to(v_a.dtype)

        def film(t: Tensor) -> Tensor:
            return t if line.head is None else t * (1 + line.head[0]) + line.head[1]

        if form == "factorization":
            product = film(f[0](v_a)) * film(f[0](v_b))
            return f[1](torch.cat([v_a + v_b, product, flag], dim=-1)).squeeze(-1)
        if form == "set":
            both = f[1](f[0](v_a)) + f[1](f[0](v_b))
            hidden = film(f[2](torch.cat([both, flag], dim=-1)))
            return f[4](f[3](hidden)).squeeze(-1)
        parts = [v_a + v_b, v_a * v_b, flag]
        if self.subgroups:
            parts[2:2] = [cell]
        if form == "full":
            parts[1:1] = [(v_a - v_b).abs()]
            parts[3:3] = [cell]
        phi = torch.cat(parts, dim=-1)
        if form == "linear":
            return f[0](film(phi)).squeeze(-1)
        if form == "decoupled":
            if line.reference is None:
                raise ValueError("the decoupled head reads Line.reference")

            def absent(x: Mapping[str, Tensor] | None) -> dict[str, Tensor] | None:
                return x and {n: torch.zeros_like(t) for n, t in x.items()}

            r_a, r_b, _ = self.gene_pair(
                u_a, u_b, line.reference, absent(x_a), absent(x_b)
            )
            parts[:2] = [r_a + r_b, r_a * r_b]
            part = torch.cat([v_a + v_b - r_a - r_b, v_a * v_b - r_a * r_b], dim=-1)
            prior = f[0](film(torch.cat(parts, dim=-1)))
            return prior.squeeze(-1) + f[1](part).squeeze(-1)
        if form in CENTERED:
            if line.reference is None:
                raise ValueError("a centred head reads Line.reference")
            part = torch.cat([v_a + v_b, v_a * v_b], dim=-1) - self.pair_centre(
                u_a, u_b, line.reference
            )
            if form == "centered_detached":
                part = part.detach()
            return f[0](film(phi)).squeeze(-1) + f[1](part).squeeze(-1)
        return f[2](f[1](film(f[0](phi)))).squeeze(-1)

    def line_term(
        self,
        u_a: Tensor,
        u_b: Tensor,
        combinatorial: Tensor,
        in_line_a: Mapping[str, Tensor],
        in_line_b: Mapping[str, Tensor],
        pair: Tensor,
        line: Line,
        x_a: Mapping[str, Tensor] | None = None,
        x_b: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        """The line term (rows,) of rows (A, B) of one line. ``u_a``, ``u_b`` are rows
        of ``line_vectors``. ``in_line_a[name]`` (rows, width of ``name``) holds the
        gene-in-line features of gene A; ``pair`` (rows, the model's pair-in-line
        width; zero columns without them) holds the pair-in-line features; the other
        arguments are those of ``features``. The ``genes`` input does not read
        ``line``. The same for (A, B) and (B, A)."""
        e_a, e_b = torch.zeros_like(u_a), torch.zeros_like(u_b)
        for name, project in self.in_line.items():
            e_a = e_a + project(in_line_a[name])
            e_b = e_b + project(in_line_b[name])
        if self.line_input == "model":
            phi = self.features(u_a, u_b, combinatorial, line, x_a, x_b)
        else:
            phi = torch.cat(
                [u_a + u_b, (u_a - u_b).abs(), u_a * u_b,
                 combinatorial.unsqueeze(-1).to(u_a.dtype)],
                dim=-1,
            )  # fmt: skip
        psi = torch.cat([phi, e_a + e_b, (e_a - e_b).abs(), e_a * e_b, pair], dim=-1)
        return self.line_head(psi).squeeze(-1)
