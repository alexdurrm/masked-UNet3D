import torch
from torch import conv3d

# internal
from masked_unet.utils.visu_utils import get_color_dict
from masked_unet.utils.voxels_utils import unravel_index, ravel_index


def is_cyclic(graph_dict):
    """
    Check if a graph cyclic or not using BFS
    Args:
        graph_dict: dict containing nodes as keys and a list of nodes as values
    Returns:
        boolean True if given graph contains a cycle
    """
    # 1. Compute incoming edges for all nodes in graph and initialize visited as 0
    visited = 0
    nodes = graph_dict.keys()
    in_degree = {n: 0 for n in nodes}  # store incoming nodes degree
    for node, list_next in graph_dict.items():
        for next in list_next:
            in_degree[next] += 1
    # 2. Pick all nodes with 0 incoming edge and add them to a queue
    queue = [n for n in nodes if in_degree[n] == 0]
    param_order = []  # leaf to root (independent to dependent)
    while queue:
        # 3. remove a vertex from the queue
        current_node = queue.pop(0)
        param_order.insert(0, current_node)
        visited += 1
        for n in graph_dict[current_node]:
            in_degree[n] -= 1
            if in_degree[n] == 0:
                queue.append(n)
    return visited != len(nodes)


@torch.no_grad()
def convert_voxels_to_mesh(voxels, thresh=0, device=None, align: str = "topleft"):
    r"""
    Adapted from https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/ops/cubify.html#cubify
    Converts a voxel to a mesh by replacing each occupied voxel with a cube
    consisting of 12 faces and 8 vertices. Shared vertices are merged, and
    internal faces are removed.
    Args:
      voxels: A Tensor of shape (D, H, W) containing labels.
      thresh: A scalar threshold. If a voxel occupancy is larger than
          thresh, the voxel is considered occupied.
      device: The device of the output meshes
      align: Defines the alignment of the mesh vertices and the grid locations.
          Has to be one of {"topleft", "corner", "center"}. See below for explanation.
          Default is "topleft".
    Returns:
      verts_list: Tensor (1, V, 3) encoding vertex positions
      faces_list: Tensor (1, F, 3) encoding faces from vertex values
      colors_list: Tensor (1, V, 3) encoding colors for each vertex

    The alignment between the vertices of the cubified mesh and the voxel locations (or pixels)
    is defined by the choice of `align`. We support three modes, as shown below for a 2x2 grid:

                X---X----         X-------X        ---------
                |   |   |         |   |   |        | X | X |
                X---X----         ---------        ---------
                |   |   |         |   |   |        | X | X |
                ---------         X-------X        ---------

                 topleft           corner            center

    In the figure, X denote the grid locations and the squares represent the added cuboids.
    When `align="topleft"`, then the top left corner of each cuboid corresponds to the
    pixel coordinate of the input grid.
    When `align="corner"`, then the corners of the output mesh span the whole grid.
    When `align="center"`, then the grid locations form the center of the cuboids.
    """
    if device is None:
        device = voxels.device

    if align not in ["topleft", "corner", "center"]:
        raise ValueError("Align mode must be one of (topleft, corner, center).")

    verts_list, faces_list, colors_list = torch.Tensor([]), torch.Tensor([]), torch.Tensor([])
    if len(voxels) == 0:
        return verts_list, faces_list, colors_list

    C, D, H, W = voxels.size()
    # vertices corresponding to a unit cube: 8x3
    cube_verts = torch.tensor(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
        ],
        dtype=torch.int64,
        device=device,
    )

    # faces corresponding to a unit cube: 12x3
    cube_faces = torch.tensor(
        [
            [0, 1, 2],
            [1, 3, 2],  # left face: 0, 1
            [2, 3, 6],
            [3, 7, 6],  # bottom face: 2, 3
            [0, 2, 6],
            [0, 6, 4],  # front face: 4, 5
            [0, 5, 1],
            [0, 4, 5],  # up face: 6, 7
            [6, 7, 5],
            [6, 5, 4],  # right face: 8, 9
            [1, 7, 3],
            [1, 5, 7],  # back face: 10, 11
        ],
        dtype=torch.int64,
        device=device,
    )

    # Define convolution kernels to find interfaces where voxels are different
    wx = torch.tensor([0.5, 0.5], device=device).view(1, 1, 1, 1, 2)
    wy = torch.tensor([0.5, 0.5], device=device).view(1, 1, 1, 2, 1)
    wz = torch.tensor([0.5, 0.5], device=device).view(1, 1, 2, 1, 1)

    # Voxel is set to 1 if its probability is > threshold, then resized to be convolved
    voxelt = voxels.gt(thresh).float()
    # C x 1 x D x H x W
    voxelt = voxelt.view(C, 1, D, H, W)

    # Perform 3 convolutions x,y,z to find interfaces, its channel-wise, voxels can be 0, 0.5 or 1
    # 0.5 mean there is an interface
    # voxelt_x can store presence values 0 or 1. 0 means we are in the volume.
    # 1 means we are outside or at the interface
    # C x 1 x (D-1) x (H-1) x (W-1)
    voxelt_x = conv3d(voxelt, wx).le(0.5).float()
    voxelt_y = conv3d(voxelt, wy).le(0.5).float()
    voxelt_z = conv3d(voxelt, wz).le(0.5).float()

    # In a shape where each voxel can contain its 6 faces (6 faces composed of 2 triangles)
    # set the faces to 0 if it is inside the volume
    # 12 x C x 1 x D x H x W
    faces_idx = torch.ones((cube_faces.size(0), C, 1, D, H, W), device=device)

    # add left face
    faces_idx[0, :, :, :, :, 1:] = voxelt_x
    faces_idx[1, :, :, :, :, 1:] = voxelt_x
    # add bottom face
    faces_idx[2, :, :, :, :-1, :] = voxelt_y
    faces_idx[3, :, :, :, :-1, :] = voxelt_y
    # add front face
    faces_idx[4, :, :, 1:, :, :] = voxelt_z
    faces_idx[5, :, :, 1:, :, :] = voxelt_z
    # add up face
    faces_idx[6, :, :, :, 1:, :] = voxelt_y
    faces_idx[7, :, :, :, 1:, :] = voxelt_y
    # add right face
    faces_idx[8, :, :, :, :, :-1] = voxelt_x
    faces_idx[9, :, :, :, :, :-1] = voxelt_x
    # add back face
    faces_idx[10, :, :, :-1, :, :] = voxelt_z
    faces_idx[11, :, :, :-1, :, :] = voxelt_z

    # Set the faces to 0 if they are outside the volume
    faces_idx *= voxelt

    # Reshape for usage
    # C x H x W x D x 12 :
    faces_idx = faces_idx.permute(1, 2, 4, 5, 3, 0).squeeze(1)  # D,H,W -> H,W,D
    # (CHWD) x 12
    faces_idx = faces_idx.contiguous()
    faces_idx = faces_idx.view(-1, cube_faces.size(0))

    # Get the indices of all non-zero values (ie. all faces)
    # Indices are composed of one index in CHWD that can be traced back to original position and
    # another index in 12 that corresponds to the face index
    # CF x 2
    linind = torch.nonzero(faces_idx, as_tuple=False)
    # Actually extract back the original positions of the voxels (c, h, w, d)
    # CF x 4
    nyxz = unravel_index(linind[:, 0], (C, H, W, D))

    if len(nyxz) == 0:
        return verts_list, faces_list, colors_list

    # Select faces thanks to their face index
    # CF x 3: faces
    faces = torch.index_select(cube_faces, 0, linind[:, 1])

    # iterate on all 3 points constituting a cube face
    grid_faces = []
    for n in range(cube_faces.size(1)):
        # Store the relative position of the nth vertex id of all faces
        # CF x 3
        xyz = torch.index_select(cube_verts, 0, faces[:, n])
        permute_idx = torch.tensor([1, 0, 2], device=device)
        yxz = torch.index_select(xyz, 1, permute_idx)  # permute for x,y,z -> y,x,z
        # Convert to volume position and convert as 1D-index
        yxz += nyxz[:, 1:]  # all (h, w, d) positions
        # CF x 1
        temp = ravel_index(yxz, (H + 1, W + 1, D + 1))
        grid_faces.append(temp)
    # Contains for all faces the 1D-index of 3 vertices
    # CF x 3
    grid_faces = torch.stack(grid_faces, dim=1)

    # Create a mesh
    y, x, z = torch.meshgrid(torch.arange(H + 1), torch.arange(W + 1), torch.arange(D + 1), indexing="ij")
    y = y.to(device=device, dtype=torch.float32)
    x = x.to(device=device, dtype=torch.float32)
    z = z.to(device=device, dtype=torch.float32)

    # Should it consider the center or the corner of the voxel
    if align == "center":
        x = x - 0.5
        y = y - 0.5
        z = z - 0.5

    # Normalize space to be between -1 and 1
    margin = 0.0 if align == "corner" else 1.0
    max_dim = max(H, W, D)
    y = y * 2.0 / (max_dim - margin) - 1.0
    x = x * 2.0 / (max_dim - margin) - 1.0
    z = z * 2.0 / (max_dim - margin) - 1.0

    # Get the list of all possible vertex positions in this referential
    # ((H+1)(W+1)(D+1)) x 3
    grid_verts = torch.stack((x, y, z), dim=3).view(-1, 3)
    num_verts = grid_verts.size(0)

    # Use num_verts to move the relative positions (channel-wise) to absolute positions w.r.t channels
    grid_faces += nyxz[:, 0].view(-1, 1) * num_verts
    # store ones C times number of vertices
    idleverts = torch.ones(num_verts * C, dtype=torch.uint8, device=device)

    #
    indices = grid_faces.flatten()
    if device.type == "cpu":
        indices = torch.unique(indices)
    idleverts.scatter_(0, indices, 0)  # store 0 at given indices
    split_size = torch.bincount(nyxz[:, 0], minlength=C)  # count number of elements per channels
    # vertices
    idleverts = idleverts.view(C, num_verts)
    # idlenum = idleverts.cumsum(1)
    idlenum = idleverts.view(C * num_verts).cumsum(0)
    verts = [
        grid_verts.index_select(0, (idleverts[c] == 0).nonzero(as_tuple=False)[:, 0])
        for c in range(C)
    ]
    verts_list = torch.cat(verts, dim=0)
    # Get faces
    faces_list = list(torch.split(grid_faces, split_size.tolist(), 0))  # split faces per channel
    # For each face, subtract vertex indexes by the number of empty vertex in their channel
    faces_list = torch.cat([nface - idlenum[nface] for nface in faces_list], dim=0)

    # Get one color triplet per vertex
    cmap = get_color_dict(unique_vals=list(range(C)), as_integer=True)
    colors_list = torch.cat(
        [torch.Tensor(cmap[c][None, :3]).repeat(verts[c].shape[0], 1) for c in range(C)],
        dim=0)
    return verts_list.unsqueeze(0), faces_list.unsqueeze(0), colors_list.to(torch.int64).unsqueeze(0)
