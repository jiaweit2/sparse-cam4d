"""Dense, bounded-memory rasterization for one synchronized camera group."""
import torch


@torch.no_grad()
def unproject_tensor(camera, rgb, depth, trusted, device):
    z = torch.tensor(depth, dtype=torch.float32, device=device)
    y = torch.arange(z.size(0), dtype=z.dtype, device=device)[:, None]
    x = torch.arange(z.size(1), dtype=z.dtype, device=device)
    xyz = torch.stack(((x - camera["cx"]) * z / camera["fx"],
                       (y - camera["cy"]) * z / camera["fy"], z), dim=-1)
    pose = z.new_tensor(camera["transform_matrix"])
    points = xyz.reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3]
    colors = torch.tensor(rgb, device=device).reshape(-1, 3)
    mask = torch.tensor(trusted, device=device).flatten()
    keep = ((z.flatten() > 0) & torch.isfinite(points).all(dim=1)).nonzero().flatten()
    return points[keep], colors[keep], mask[keep]


@torch.no_grad()
def project_tensor(camera, points, colors, trusted, chunk_size=524_288):
    width, height = camera["width"], camera["height"]
    if not len(points):
        return colors.new_zeros((height, width, 4)).cpu().numpy()
    pose = points.new_tensor(camera["transform_matrix"])
    # Positive FP32 depths sort by their bits. The low word breaks depth ties
    # in favor of the last trusted sample, like NumPy's indexed assignment.
    # A closer untrusted point must still occlude all more distant RGB.
    empty = 0xffffffff
    winner = torch.full((height * width + 1,), torch.iinfo(torch.int64).max,
                        device=points.device, dtype=torch.int64)
    for start in range(0, len(points), chunk_size):
        chunk = points[start:start + chunk_size]
        x, y, z = ((chunk - pose[:3, 3]) @ pose[:3, :3]).unbind(1)
        u = (camera["fx"] * x / z + camera["cx"]).round()
        v = (camera["fy"] * y / z + camera["cy"]).round()
        valid = torch.isfinite(z) & (z > 1e-6) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        pixel = torch.where(valid, v.long() * width + u.long(), height * width)
        index = torch.arange(start + 1, start + len(chunk) + 1, device=points.device)
        tie = empty - torch.where(trusted[start:start + len(chunk)], index, 0)
        key = (z.contiguous().view(torch.int32).long() << 32) | tie
        winner.scatter_reduce_(0, pixel, key, reduce="amin")
    index = empty - (winner[:-1] & empty)
    alpha = index.ne(0).to(torch.uint8).mul_(255)
    rgb = colors[(index - 1).clamp_min_(0)]
    rgb.masked_fill_(index[:, None] == 0, 0)
    return torch.cat((rgb, alpha[:, None]), dim=1).view(height, width, 4).cpu().numpy()
