"""Necessary pin-distance bounds for the viewer's edge-strain limit."""

from heapq import heappop, heappush
from typing import NamedTuple

import numpy as np


class PinStrainBounds(NamedTuple):
    fixed_positions: np.ndarray
    max_distance_m: np.ndarray

    def conflicts(self, targets):
        """Count landmarks in each frame that cannot reach another hard pin."""
        fixed = np.broadcast_to(self.fixed_positions, (len(targets), *self.fixed_positions.shape))
        pins = np.concatenate((targets, fixed), axis=1)
        distances = np.linalg.norm(targets[:, :, None] - pins[:, None, :], axis=-1)
        return np.count_nonzero(np.any(distances > self.max_distance_m + 1e-9, axis=-1), axis=-1)


def pin_strain_bounds(vertices, edges, landmarks, fixed, max_strain):
    """Bound pin separation by the stretch limit along the shortest rest path."""
    graph = [[] for _ in vertices]
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    for (a, b), length in zip(edges, lengths):
        graph[a].append((b, length))
        graph[b].append((a, length))
    pins = np.concatenate((landmarks, fixed))
    lengths = np.stack([shortest_distances(graph, start)[pins] for start in landmarks])
    return PinStrainBounds(vertices[fixed], lengths * (1 + max_strain))


def shortest_distances(graph, start):
    distances = np.full(len(graph), np.inf)
    distances[start] = 0
    queue = [(0., start)]
    while queue:
        length, vertex = heappop(queue)
        if length != distances[vertex]:
            continue
        for neighbor, edge in graph[vertex]:
            distance = length + edge
            if distance < distances[neighbor]:
                distances[neighbor] = distance
                heappush(queue, (distance, neighbor))
    return distances
