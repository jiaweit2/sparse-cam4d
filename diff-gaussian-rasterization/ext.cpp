/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include <torch/extension.h>
#include <pybind11/stl.h>
#include "rasterize_points.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // The tile-count readback blocks the host. Let the other GPU launch work meanwhile.
  using ReleaseGIL = pybind11::call_guard<pybind11::gil_scoped_release>;
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA, ReleaseGIL());
  m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA, ReleaseGIL());
  m.def("mark_visible", &markVisible, ReleaseGIL());
}