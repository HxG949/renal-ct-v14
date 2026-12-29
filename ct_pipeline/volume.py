"""NIfTI geometry, in-plane mask support, surface export and optional reference metrics."""
import numpy as np
import nibabel as nib
from scipy.ndimage import binary_dilation

from .detect import iou


class Scan:
    def __init__(self, path, layout):
        self.source = nib.load(path)
        if len(self.source.shape) != 3 or min(self.source.shape) < 1:
            raise ValueError("Input must be a non-empty 3D CT")
        self.ras = layout == "ras_xy"
        affine = self.source.affine
        if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-10:
            raise ValueError("Invalid affine")
        native = nib.orientations.io_orientation(affine)
        canonical = nib.orientations.axcodes2ornt(("R", "A", "S"))
        self.forward = nib.orientations.ornt_transform(native, canonical)
        self.reverse = nib.orientations.ornt_transform(canonical, native)
        self.data = self.to_planes(self.source.get_fdata(dtype=np.float32))
        if not np.isfinite(self.data).all():
            raise ValueError("Non-finite CT values")
        self.units = self.source.header.get_xyzt_units()[0]
        self.mm = {"mm": 1, "meter": 1000, "micron": .001}.get(self.units)
        self.working_affine = affine.copy()
        if self.ras:
            trans = nib.orientations.inv_ornt_aff(self.forward, self.source.shape)
            self.working_affine = (affine @ trans)[:, [1, 0, 2, 3]]

    def to_planes(self, data):
        if not self.ras:
            return data
        return nib.orientations.apply_orientation(data, self.forward).swapaxes(0, 1)

    def restore(self, planes):
        if not self.ras:
            return planes
        return nib.orientations.apply_orientation(planes.swapaxes(0, 1), self.reverse)

    def save(self, path, mask):
        original = self.restore(mask)
        out = nib.Nifti1Image(original.astype(np.uint8), self.source.affine)
        out.header.set_xyzt_units(self.units)
        for key in ("sform", "qform"):
            matrix, code = getattr(self.source, "get_"+key)(coded=True)
            if code:
                getattr(out, "set_"+key)(matrix, int(code))
        nib.save(out, path)

    def reference(self, path, label_id):
        label = nib.load(path)
        if label.shape != self.source.shape or not np.allclose(
                label.affine, self.source.affine, rtol=0, atol=1e-4):
            raise ValueError("CT and reference geometry disagree")
        values = self.to_planes(label.get_fdata(dtype=np.float32))
        if not np.isfinite(values).all() or not np.allclose(values, np.rint(values), rtol=0, atol=1e-4):
            raise ValueError("Reference must contain integer labels")
        return np.rint(values) == label_id


def refine(mask, linear, radius):
    if not radius:
        return mask.copy()
    basis = linear[:, :2]
    size = int(np.ceil(radius / np.linalg.svd(basis, compute_uv=False).min()))
    if size > 128:
        raise ValueError("Check spacing and refinement radius")
    offsets = np.mgrid[-size:size+1, -size:size+1].reshape(2, -1)
    disk = (np.linalg.norm(basis @ offsets, axis=0) <= radius).reshape(2*size+1, -1)
    result = mask.copy()
    for z in range(1, mask.shape[2]-1):
        a, b, c = (mask[:, :, k] for k in (z-1, z, z+1))
        if a.any() and b.any() and c.any():
            result[:, :, z] &= binary_dilation(a | c, structure=disk)
    return result


def save_surface(path, mask, affine_mm):
    if not mask.any():
        return 0
    from skimage.measure import marching_cubes
    verts, faces, _, _ = marching_cubes(np.pad(mask.astype("f"), 1), level=.5,
                                         gradient_direction="ascent", allow_degenerate=False)
    verts = nib.affines.apply_affine(affine_mm, verts.astype("f8")-1)
    triangles = verts[faces]
    a, b, c = triangles.transpose(1, 0, 2)
    if np.einsum("ij,ij->", a, np.cross(b, c)) < 0:
        triangles = triangles[:, ::-1, :]
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
    records = np.zeros(len(faces), dtype=[("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
    records["n"], records["v"] = normals, triangles
    with path.open("xb") as f:
        f.write(b"CT segmentation | RAS mm | research".ljust(80, b" "))
        f.write(len(faces).to_bytes(4, "little"))
        f.write(records.tobytes())
    return len(faces)


def score(truth, stages, masks):
    """Match the project's one enclosing target box per positive slice."""
    references = []
    for z in range(truth.shape[2]):
        y, x = np.nonzero(truth[:, :, z])
        references.append([int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)] if x.size else None)
    result = {"detection": {}, "segmentation": {}}
    for name, boxes in stages.items():
        tp = sum(1 for gt, bb in zip(references, boxes, strict=True)
                 if gt is not None and any(iou(b, gt) >= .5 for b in bb))
        result["detection"][name] = dict(tp=tp, fp=sum(map(len, boxes))-tp,
                                         fn=sum(r is not None for r in references)-tp)
    for name, mask in masks.items():
        gt, pred, overlap = int(truth.sum()), int(mask.sum()), int((truth & mask).sum())
        result["segmentation"][name] = dict(gt=gt, pred=pred, intersection=overlap,
                                             dice=2*overlap/(gt+pred) if gt+pred else None)
    return result
