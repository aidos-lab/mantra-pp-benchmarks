"""Edge features of a graph whose nodes have coordinates."""

import torch
from torch_geometric.transforms import BaseTransform


class EdgeVectors(BaseTransform):
    """Write the vector along every edge of `edge_index`.

    Row `e` is the position of the sending node of edge `e` relative to
    the receiving one, `source[edge_index[0, e]] - source[edge_index[1, e]]`,
    so the two directions of an undirected edge carry opposite vectors.
    On the one-skeleton with the lattice coordinates these are the
    lattice vectors along the edges of the triangulation, which GINE
    reads from `edge_attr`.

    Parameters
    ----------
    source : str
        Attribute holding one coordinate row per node.
    target : str
        Attribute to write, one row per column of `edge_index`.
    columns : int, optional
        Leading columns of `source` that are the position; all by default.
        On a Hasse diagram the positions are the barycentres in `x`, ahead
        of the one-hot of the rank.
    """

    def __init__(
        self,
        source: str = "coords",
        target: str = "edge_attr",
        columns: int | None = None,
    ):
        super().__init__()
        self.source = source
        self.target = target
        self.columns = columns

    def forward(self, data):
        points = torch.as_tensor(data[self.source], dtype=torch.float32)
        points = points[:, : self.columns]
        sender, receiver = data.edge_index
        data[self.target] = points[sender] - points[receiver]
        return data

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(source={self.source!r}, target={self.target!r})"
