# Vendored PyG HGTConv

Source: https://github.com/pyg-team/pytorch_geometric, tag `2.3.1`. `torch_geometric/nn/conv/hgt_conv.py` is copied
as released to `hgt_conv.py` (204 lines, SHA-256 `0778c4895d47c5ee5137ac10e5f8030defe4682e0f211b84a0272da8b9e4c9f5`).

Licence: MIT (PyG).

Why: PyG 2.3.1 is the last release with the HGTConv that MiT4SL's released code uses. That layer has the `group`
argument (MiT4SL passes `group='sum'`). It calls `propagate` once for each relation, with a softmax inside each
relation, and then sums the relations. From PyG 2.4.0, the layer uses one softmax over all incoming edges of a node and
has no `group` argument. `hpc/mit4sl/train.py` loads this file by its path, sets `model.HGTConv` of the official code to
its class, and runs it on PyG 2.6.1. `hpc/mit4sl/setup.sh` runs one forward pass on a toy graph to check it.

Local changes: none.
