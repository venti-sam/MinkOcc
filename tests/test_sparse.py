import torch
import torch.nn.functional as F

from minkocc.sparse import (
    SparseConv3d,
    SparseGenerativeConvTranspose3d,
    SparseTensor,
    decode_keys,
    encode_coords,
    kernel_offsets,
    union_add,
)
from minkocc.sparse.backend import _GatherGemmScatter


def _random_sparse(n=60, size=8, channels=3, batch=2, stride=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    coords = torch.randint(0, size, (n, 3), generator=g) * stride
    b = torch.randint(0, batch, (n, 1), generator=g)
    coords = torch.unique(torch.cat([b, coords], dim=1), dim=0)
    feats = torch.randn(coords.shape[0], channels, generator=g, dtype=torch.float64)
    return SparseTensor(coords, feats, stride=stride, batch_size=batch)


def _to_dense(x: SparseTensor, size: int):
    c = x.feats.shape[1]
    dense = torch.zeros(x.batch_size, c, size, size, size, dtype=x.feats.dtype)
    s = x.stride
    dense[x.coords[:, 0], :, x.coords[:, 1] // s, x.coords[:, 2] // s, x.coords[:, 3] // s] = (
        x.feats
    )
    return dense


def _dense_weight(weight: torch.Tensor, k: int) -> torch.Tensor:
    # sparse weight (K, Cin, Cout) in kernel_offsets order -> conv3d (Cout, Cin, k, k, k)
    return weight.reshape(k, k, k, weight.shape[1], weight.shape[2]).permute(4, 3, 0, 1, 2)


def test_encode_decode_roundtrip_with_negative_coords():
    coords = torch.tensor([[0, -5, 3, 0], [3, 100, -200, 7], [1, -32768, 32767, -1]])
    assert torch.equal(decode_keys(encode_coords(coords)), coords)


def test_kernel_offsets_order():
    off = kernel_offsets(3)
    assert off.shape == (27, 3)
    assert off[0].tolist() == [-1, -1, -1] and off[13].tolist() == [0, 0, 0]
    assert kernel_offsets(2).unique().tolist() == [0, 1]
    assert kernel_offsets(4).unique().tolist() == [-1, 0, 1, 2]


def test_stride1_conv_matches_dense():
    x = _random_sparse()
    conv = SparseConv3d(3, 4, kernel_size=3).double()
    y = conv(x)
    assert torch.equal(y.coords, x.coords)
    dense = F.conv3d(_to_dense(x, 8), _dense_weight(conv.weight, 3), padding=1)
    ref = dense[x.coords[:, 0], :, x.coords[:, 1], x.coords[:, 2], x.coords[:, 3]]
    torch.testing.assert_close(y.feats.double(), ref, rtol=1e-6, atol=1e-6)


def test_strided_conv_matches_dense():
    x = _random_sparse(size=8)
    conv = SparseConv3d(3, 5, kernel_size=3, stride=2).double()
    y = conv(x)
    assert y.stride == 2
    assert (y.coords[:, 1:] % 2 == 0).all()
    dense = F.conv3d(_to_dense(x, 8), _dense_weight(conv.weight, 3), stride=2, padding=1)
    j = y.coords[:, 1:] // 2
    ref = dense[y.coords[:, 0], :, j[:, 0], j[:, 1], j[:, 2]]
    torch.testing.assert_close(y.feats.double(), ref, rtol=1e-6, atol=1e-6)


def test_residual_branches_share_coordinates():
    x = _random_sparse()
    a = SparseConv3d(3, 4, 3, stride=2).double()(x)
    b = SparseConv3d(3, 4, 1, stride=2).double()(x)
    assert a.coords is b.coords
    assert torch.equal((a + b).feats, a.feats + b.feats)


def test_generative_transpose_matches_dense():
    x = _random_sparse(size=4, stride=2)
    up = SparseGenerativeConvTranspose3d(3, 2, kernel_size=2, stride=2).double()
    y = up(x)
    assert y.stride == 1
    # Every input voxel creates its 8 children.
    expected = set()
    for b, cx, cy, cz in x.coords.tolist():
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    expected.add((b, cx + dx, cy + dy, cz + dz))
    assert set(map(tuple, y.coords.tolist())) == expected
    w = up.weight.reshape(2, 2, 2, 3, 2).permute(3, 4, 0, 1, 2)  # (Cin, Cout, k, k, k)
    dense = F.conv_transpose3d(_to_dense(x, 4), w, stride=2)
    ref = dense[y.coords[:, 0], :, y.coords[:, 1], y.coords[:, 2], y.coords[:, 3]]
    torch.testing.assert_close(y.feats.double(), ref, rtol=1e-6, atol=1e-6)


def test_generative_transpose_kernel4_creates_overlapping_children():
    coords = torch.tensor([[0, 0, 0, 0]])
    x = SparseTensor(coords, torch.ones(1, 1), stride=2, batch_size=1)
    y = SparseGenerativeConvTranspose3d(1, 1, kernel_size=4, stride=2)(x)
    assert len(y) == 64
    assert y.coords[:, 1:].min() == -1 and y.coords[:, 1:].max() == 2


def test_gather_gemm_scatter_gradcheck():
    torch.manual_seed(0)
    feats = torch.randn(7, 3, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    in_idx = torch.tensor([0, 1, 2, 3, 6, 6, 5])
    out_idx = torch.tensor([0, 0, 1, 2, 3, 0, 4])
    counts = [4, 3]
    assert torch.autograd.gradcheck(
        lambda f, w: _GatherGemmScatter.apply(f, w, in_idx, out_idx, counts, 5), (feats, weight)
    )


def test_union_add_sums_overlap():
    a = SparseTensor(torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]]), torch.tensor([[1.0], [2.0]]))
    b = SparseTensor(torch.tensor([[0, 1, 0, 0], [0, 2, 0, 0]]), torch.tensor([[10.0], [20.0]]))
    c = union_add(a, b)
    got = {tuple(k): v for k, v in zip(c.coords.tolist(), c.feats[:, 0].tolist())}
    assert got == {(0, 0, 0, 0): 1.0, (0, 1, 0, 0): 12.0, (0, 2, 0, 0): 20.0}


def test_conv_under_autocast_matches_float32():
    """Regression: under AMP the GEMMs ran in bf16 but were added into a float32
    buffer, so `train.amp=true` crashed on the first sparse convolution."""
    x = _random_sparse(n=200, channels=16)
    x = SparseTensor(x.coords, x.feats.float(), x.stride, x.batch_size)
    conv = SparseConv3d(16, 8, 3, 1)
    ref = conv(x).feats
    feats = x.feats.clone().requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = conv(SparseTensor(x.coords, feats, x.stride, x.batch_size)).feats
    assert out.dtype == torch.float32  # sums over kernel offsets stay in float32
    assert torch.allclose(out, ref, rtol=0.05, atol=0.05)
    out.sum().backward()
    assert feats.grad.dtype == torch.float32 and torch.isfinite(feats.grad).all()
    assert conv.weight.grad.dtype == torch.float32 and torch.isfinite(conv.weight.grad).all()
