#!/usr/bin/env python3
"""
Write a lighter copy of a glTF binary (.glb) model, with fewer triangles.

Usage: simplify_glb.py INPUT.glb OUTPUT.glb [CELL]

Vertices of one connected piece of a mesh that lie in the same cube of CELL meters (default 0.02)
and face about the same way are merged into one, and triangles that become lines or points are
left out. Pieces that are
not connected, such as the two sides of a texture seam, are never merged, so texture
coordinates stay right. Nodes, materials, textures and images are copied as they are.

Needs only numpy and scipy.
"""

import json
import struct
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# glTF component types
TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
SIZES = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
# Attributes that do not stay right when vertices are averaged
DROPPED = ('TANGENT', 'JOINTS_0', 'WEIGHTS_0')


def read_glb(path):
    """Return the JSON part and the binary part of a .glb file."""
    data = open(path, 'rb').read()
    magic, version, _ = struct.unpack_from('<4sII', data)
    if magic != b'glTF' or version != 2:
        raise ValueError(f'{path}: not a glTF 2 binary file')
    chunks, offset = {}, 12
    while offset < len(data):
        length, kind = struct.unpack_from('<I4s', data, offset)
        chunks[kind] = data[offset + 8:offset + 8 + length]
        offset += 8 + length
    return json.loads(chunks[b'JSON']), chunks.get(b'BIN\x00', b'')


def accessor(gltf, binary, index):
    """Return the values of an accessor as a (count, size) array, floats if normalized."""
    info = gltf['accessors'][index]
    dtype = np.dtype(TYPES[info['componentType']])
    size, count = SIZES[info['type']], info['count']
    if 'sparse' in info or 'bufferView' not in info:
        raise ValueError('sparse accessors are not supported')
    view = gltf['bufferViews'][info['bufferView']]
    start = view.get('byteOffset', 0) + info.get('byteOffset', 0)
    stride = view.get('byteStride', dtype.itemsize * size)
    values = np.ndarray((count, size), dtype, binary, start, (stride, dtype.itemsize)).copy()
    if info.get('normalized'):
        values = np.maximum(values / np.iinfo(dtype).max, -1).astype(np.float32)
    return values


def world_matrices(gltf):
    """Return {node index: 4x4 matrix from the node to the scene}."""
    matrices = {}

    def visit(index, parent):
        node = gltf['nodes'][index]
        matrix = parent @ local_matrix(node)
        matrices[index] = matrix
        for child in node.get('children', []):
            visit(child, matrix)

    for root in gltf['scenes'][gltf.get('scene', 0)]['nodes']:
        visit(root, np.eye(4))
    return matrices


def local_matrix(node):
    if 'matrix' in node:
        return np.array(node['matrix'], float).reshape(4, 4).T
    x, y, z, w = node.get('rotation', [0, 0, 0, 1])
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * node.get('scale', [1, 1, 1])
    matrix[:3, 3] = node.get('translation', [0, 0, 0])
    return matrix


def simplify(positions, triangles, attributes, cell):
    """Merge the vertices of each connected piece per cell. Returns the new arrays."""
    count = len(positions)
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), (count, count))
    _, piece = connected_components(graph, directed=False)
    keys = [piece, np.floor(positions / cell).astype(np.int64)]
    if 'NORMAL' in attributes:
        # Also by the direction the vertex faces, so that the two sides of a thin part, such as
        # glass, are not merged: the main axis of the normal and its sign
        normals = attributes['NORMAL']
        axis = np.abs(normals).argmax(axis=1)
        keys.append(axis * 2 + (normals[np.arange(count), axis] > 0))
    keys = np.column_stack(keys)
    _, cluster = np.unique(keys, axis=0, return_inverse=True)
    cluster = cluster.ravel()
    clusters = cluster.max() + 1
    weights = np.bincount(cluster, minlength=clusters)[:, None]

    def average(values):
        total = np.zeros((clusters, values.shape[1]))
        np.add.at(total, cluster, values)
        return total / weights

    positions = average(positions)
    attributes = {name: average(values) for name, values in attributes.items()}
    if 'NORMAL' in attributes:
        normals = attributes['NORMAL']
        attributes['NORMAL'] = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)

    triangles = cluster[triangles]
    a, b, c = triangles.T
    triangles = triangles[(a != b) & (b != c) & (a != c)]
    _, first = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
    triangles = triangles[np.sort(first)]

    # Leave out vertices that no triangle uses any more
    used = np.unique(triangles)
    renumber = np.zeros(clusters, np.int64)
    renumber[used] = np.arange(len(used))
    return (positions[used], renumber[triangles],
            {name: values[used] for name, values in attributes.items()})


class Writer:
    """Collects buffer views and accessors for the new binary part."""

    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []

    def view(self, data, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        view = {'buffer': 0, 'byteOffset': len(self.data), 'byteLength': len(data)}
        if target:
            view['target'] = target
        self.data += data
        self.views.append(view)
        return len(self.views) - 1

    def accessor(self, values, indices=False):
        if indices:
            values = values.astype(np.uint16 if values.max() < 65535 else np.uint32).ravel()
            info = {'componentType': 5123 if values.dtype == np.uint16 else 5125, 'type': 'SCALAR'}
        else:
            values = values.astype(np.float32)
            info = {'componentType': 5126, 'type': {2: 'VEC2', 3: 'VEC3', 4: 'VEC4'}[values.shape[1]]}
        info.update(bufferView=self.view(values.tobytes(), 34963 if indices else 34962), count=len(values))
        if not indices:
            info.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        self.accessors.append(info)
        return len(self.accessors) - 1


def main(source, target, cell=0.02):
    gltf, binary = read_glb(source)
    matrices = world_matrices(gltf)
    # The cell size in the units of each mesh, from the scale of the node that shows it
    scales = {}
    for index, node in enumerate(gltf['nodes']):
        if 'mesh' in node and index in matrices:
            scales.setdefault(node['mesh'], abs(np.linalg.det(matrices[index][:3, :3])) ** (1 / 3))

    writer = Writer()
    before = after = 0
    for index, mesh in enumerate(gltf['meshes']):
        for primitive in mesh['primitives']:
            if primitive.get('mode', 4) != 4 or 'indices' not in primitive:
                raise ValueError(f'mesh {mesh.get("name")}: only indexed triangles are supported')
            attributes = {name: accessor(gltf, binary, i).astype(float)
                          for name, i in primitive['attributes'].items() if name not in DROPPED}
            positions = attributes.pop('POSITION')
            triangles = accessor(gltf, binary, primitive['indices']).reshape(-1, 3).astype(np.int64)
            before += len(triangles)
            positions, triangles, attributes = simplify(
                positions, triangles, attributes, cell / scales.get(index, 1))
            after += len(triangles)
            primitive['attributes'] = {name: writer.accessor(values)
                                       for name, values in {'POSITION': positions, **attributes}.items()}
            primitive['indices'] = writer.accessor(triangles, indices=True)
            primitive.pop('targets', None)

    for image in gltf.get('images', []):
        if 'bufferView' in image:
            view = gltf['bufferViews'][image['bufferView']]
            start = view.get('byteOffset', 0)
            image['bufferView'] = writer.view(binary[start:start + view['byteLength']])
    gltf['accessors'] = writer.accessors
    gltf['bufferViews'] = writer.views
    while len(writer.data) % 4:
        writer.data.append(0)
    gltf['buffers'] = [{'byteLength': len(writer.data)}]
    gltf['asset']['generator'] = f'simplify_glb.py, from {gltf["asset"].get("generator", "?")}'

    text = json.dumps(gltf, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    with open(target, 'wb') as file:
        file.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(text) + 8 + len(writer.data)))
        file.write(struct.pack('<I4s', len(text), b'JSON') + text)
        file.write(struct.pack('<I4s', len(writer.data), b'BIN\x00') + writer.data)
    print(f'{before} triangles -> {after}')


if __name__ == '__main__':
    if not 3 <= len(sys.argv) <= 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], *map(float, sys.argv[3:]))
