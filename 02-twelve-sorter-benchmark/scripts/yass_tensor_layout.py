"""Apply the C-contiguous input contract of YASS's in-place CUDA rowshift extension."""
from pathlib import Path
import sys

target = Path(sys.argv[1]) / "deconvolve/match_pursuit_gpu_new.py"
original = "self.data = torch.from_numpy(self.data_cpu).float().cuda()"
fixed = original + ".contiguous()"
source = target.read_text()
if fixed not in source:
    if source.count(original) != 1:
        raise RuntimeError("Unexpected YASS source at the GPU data loader")
    target.write_text(source.replace(original, fixed))

# A template can overlap zero units. Preserve the spline time dimension;
# the native batch uses the first template's width and stride for all units.
source = target.read_text()
old_transform = "    # loop over every channel?\n    splines = ["
new_transform = """    if template.shape[0] == 0:
        return np.empty((0, template.shape[1] + order + 1), dtype=np.float32)
    # loop over every channel?
    splines = ["""
old_upload = "torch.from_numpy(self.coefficients[p]).float().cuda(),"
new_upload = """(torch.from_numpy(self.coefficients[p]).float().cuda()
                 if len(vis_units[p]) else
                 torch.empty(self.coefficients[p].shape, dtype=torch.float32, device="cuda")),"""
for before, after in ((old_transform, new_transform), (old_upload, new_upload)):
    if after not in source:
        if source.count(before) != 1:
            raise RuntimeError("Unexpected YASS deconvolution spline construction")
        source = source.replace(before, after)
if source != target.read_text():
    target.write_text(source)

# The same layout contract applies at the spline extension boundary.
for module in ("residual/residual_gpu.py", "soft_assignment/template.py", "soft_assignment/noise.py"):
    path = Path(sys.argv[1]) / module
    code = path.read_text()
    replacements = (
        ("deconv.Template(nzData, nzInd)", "deconv.Template(nzData.contiguous(), nzInd.contiguous())"),
        ("deconv.Template(temp, channels)", "deconv.Template(temp.contiguous(), channels.contiguous())"),
        ("torch.from_numpy(coefficients).cuda(), template.indices", "torch.from_numpy(coefficients).cuda().contiguous(), template.indices.contiguous()"),
        ("torch.from_numpy(coefficients[p]).cuda(), self.temp_temp_cpp[p].indices", "torch.from_numpy(coefficients[p]).cuda().contiguous(), self.temp_temp_cpp[p].indices.contiguous()"),
        ("objective = torch.from_numpy(data_chunk).cuda()\n", "objective = torch.from_numpy(data_chunk).cuda().contiguous()\n"),
    )
    for old, new in replacements:
        code = code.replace(old, new)
    if code != path.read_text():
        path.write_text(code)

# Use the same device for the channel table and its spike-unit indices.
template = Path(sys.argv[1]) / "soft_assignment/template.py"
old = "c_index = self.chans[spike_train_batch[:, 1]].long()"
new = "c_index = self.chans.to(spike_train_batch.device)[spike_train_batch[:, 1]].long()"
code = template.read_text()
if code.count(new) != 2:
    if code.count(old) != 2:
        raise RuntimeError("Unexpected YASS soft-assignment channel indexing")
    template.write_text(code.replace(old, new))

# A requested template can have no spikes in this chunk. Its unit ID still
# needs an output row for the existing zero-spike template fallback.
templates = Path(sys.argv[1]) / "template.py"
code = templates.read_text()
old_count = "    n_units = np.max(np.load(fname_spike_train)[:, 1]) + 1\n\n    if unit_ids is None:"
new_count = """    spike_units = np.load(fname_spike_train)[:, 1]
    n_units = int(spike_units.max()) + 1 if spike_units.size else 0
    if unit_ids is not None and len(unit_ids):
        n_units = max(n_units, int(np.max(unit_ids)) + 1)

    if unit_ids is None:"""
if new_count not in code:
    if code.count(old_count) != 1:
        raise RuntimeError("Unexpected YASS template unit count")
    templates.write_text(code.replace(old_count, new_count))

# A filtered partial residual can contain zero templates and zero spikes.
# The CUDA batch constructor reads temps[0]. Keep the ordinary residual
# writer in this case: it copies each input chunk with zero subtractions.
residual = Path(sys.argv[1]) / "residual/residual_gpu.py"
code = residual.read_text()
old_residual = "            # make bsplines\n            self.make_bsplines_parallel()"
new_residual = """            # The spline constructor requires at least one template.
            if self.n_units:
                self.make_bsplines_parallel()
            elif len(self.spike_train):
                raise ValueError("Residual events have no corresponding templates")"""
if new_residual not in code:
    if code.count(old_residual) != 1:
        raise RuntimeError("Unexpected YASS residual initialization")
    residual.write_text(code.replace(old_residual, new_residual))

# YASS passes a dense symmetric adjacency array to NetworkX at the merge step.
# NetworkX 3 exposes this conversion under the array API.
for module in ("merge/merge.py", "merge/util.py"):
    path = Path(sys.argv[1]) / module
    source = path.read_text()
    old_graph = "nx.from_numpy_matrix(merge_matrix)"
    new_graph = "nx.from_numpy_array(merge_matrix)"
    if new_graph not in source:
        if source.count(old_graph) != 1:
            raise RuntimeError(f"Unexpected YASS adjacency conversion in {module}")
        path.write_text(source.replace(old_graph, new_graph))

# The spline kernel reads the amplitude vector as float32. The integer
# fill value in upstream YASS makes torch.full infer int64 on PyTorch 1.13.
old = "torch.full( (ii_end - ii_start, ), 2 ).cuda()"
new = "obj.new_full((ii_end - ii_start,), 2.0)"
code = template.read_text()
if new not in code:
    if code.count(old) != 1:
        raise RuntimeError("Unexpected YASS soft-assignment spline amplitude")
    template.write_text(code.replace(old, new))
