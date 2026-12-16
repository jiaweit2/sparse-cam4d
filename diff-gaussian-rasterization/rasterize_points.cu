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

#include <math.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdio>
#include <sstream>
#include <iostream>
#include <tuple>
#include <stdio.h>
#include <cuda_runtime_api.h>
#include <memory>
#include "rasterize_points.h"
#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/rasterizer.h"
#include "cuda_rasterizer/rasterizer_impl.h"
#include <fstream>
#include <string>
#include <functional>

static void checkDevices(const torch::Tensor& means, at::TensorList inputs) {
  for (const auto& input : inputs) {
    TORCH_CHECK(input.device() == means.device(), "Rasterizer input on ", input.device(),
                " but means3D on ", means.device());
  }
}

std::function<char*(size_t N)> resizeFunctional(torch::Tensor& t) {
    auto lambda = [&t](size_t N) {
        t.resize_({(long long)N});
		return reinterpret_cast<char*>(t.contiguous().data_ptr());
    };
    return lambda;
}

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansCUDA(
	const torch::Tensor& background,
	const torch::Tensor& means3D,
    const torch::Tensor& colors,
	const torch::Tensor& flows,
    const torch::Tensor& opacity,
	const torch::Tensor& ts,
	const torch::Tensor& scales,
	const torch::Tensor& scales_t,
	const torch::Tensor& rotations,
	const torch::Tensor& rotations_r,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx,
	const float tan_fovy,
    const int image_height,
    const int image_width,
	const torch::Tensor& sh,
	const int degree,
	const int degree_t,
	const torch::Tensor& campos,
	const float timestamp,
	const float time_duration,
	const bool rot_4d,
	const int gaussian_dim,
	const bool force_sh_3d,
	const bool prefiltered,
	const bool debug,
	const bool rgb_only)
{
  const c10::cuda::CUDAGuard guard(means3D.device());
  checkDevices(means3D, {background, colors, flows, opacity, ts, scales, scales_t, rotations,
                         rotations_r, cov3D_precomp, viewmatrix, projmatrix, sh, campos});
  if (means3D.ndimension() != 2 || means3D.size(1) != 3) {
    AT_ERROR("means3D must have dimensions (num_points, 3)");
  }

  const int P = means3D.size(0);
  const int H = image_height;
  const int W = image_width;

  auto int_opts = means3D.options().dtype(torch::kInt32);
  auto float_opts = means3D.options().dtype(torch::kFloat32);

  const auto empty = torch::empty({0}, float_opts);
  // The render kernel writes every pixel, even for tiles with no contributions.
  torch::Tensor out_color = P ? torch::empty({NUM_CHANNELS, H, W}, float_opts) : torch::zeros({NUM_CHANNELS, H, W}, float_opts);
  torch::Tensor out_flow = rgb_only ? empty : torch::zeros({2, H, W}, float_opts);
  torch::Tensor out_depth = rgb_only ? empty : torch::zeros({1, H, W}, float_opts);
  torch::Tensor out_T = rgb_only ? empty : torch::zeros({1, H, W}, float_opts);
  torch::Tensor radii = torch::empty({P}, int_opts);  // Initialized before any culling in preprocessCUDA.
  // Conditional 4D preprocessing writes every mean read by backward (positive radius).
  torch::Tensor out_means3D = rgb_only && rot_4d && !cov3D_precomp.numel()
      ? torch::empty({P, 3}, float_opts) : means3D.clone();

  const auto device = means3D.device();
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);

  int rendered = 0;
  if(P != 0)
  {
	  int M = 0;
	  if(sh.size(0) != 0)
	  {
		M = sh.size(1);
      }

	  rendered = CudaRasterizer::Rasterizer::forward(
	    geomFunc,
		binningFunc,
		imgFunc,
	    P, degree, degree_t, M,
		background.contiguous().data<float>(),
		W, H,
		means3D.contiguous().data<float>(),
		out_means3D.contiguous().data<float>(),
		sh.contiguous().data_ptr<float>(),
		colors.contiguous().data<float>(),
		rgb_only ? nullptr : flows.contiguous().data<float>(),
		opacity.contiguous().data<float>(),
		ts.contiguous().data_ptr<float>(),
		scales.contiguous().data_ptr<float>(),
		scales_t.contiguous().data_ptr<float>(),
		scale_modifier,
		rotations.contiguous().data_ptr<float>(),
		rotations_r.contiguous().data_ptr<float>(),
		cov3D_precomp.contiguous().data<float>(),
		viewmatrix.contiguous().data<float>(),
		projmatrix.contiguous().data<float>(),
		campos.contiguous().data<float>(),
		timestamp,
		time_duration,
		rot_4d,
		gaussian_dim,
		force_sh_3d,
		tan_fovx,
		tan_fovy,
		prefiltered,
		out_color.contiguous().data<float>(),
		rgb_only ? nullptr : out_flow.data_ptr<float>(),
		rgb_only ? nullptr : out_depth.data_ptr<float>(),
		rgb_only ? nullptr : out_T.data_ptr<float>(),
		radii.contiguous().data<int>(),
		debug);
  }
  torch::Tensor covs3D_com = rgb_only ? empty : torch::empty({0, 6}, float_opts);
  if (!rgb_only && P != 0) {
    char* geo_ptr = reinterpret_cast<char*>(geomBuffer.data_ptr());
    CudaRasterizer::GeometryState geoState = CudaRasterizer::GeometryState::fromChunk(geo_ptr, P);
    covs3D_com = torch::from_blob(geoState.cov3D, {P, 6}, float_opts);
  }
  return std::make_tuple(rendered, out_color, out_flow, out_depth, out_T, radii, geomBuffer, binningBuffer, imgBuffer, covs3D_com, out_means3D);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
 RasterizeGaussiansBackwardCUDA(
 	const torch::Tensor& background,
	const torch::Tensor& means3D,
	const torch::Tensor& out_means3D,
	const torch::Tensor& radii,
    const torch::Tensor& colors,
	const torch::Tensor& flows_2d,
    const torch::Tensor& opacities,
    const torch::Tensor& ts,
	const torch::Tensor& scales,
	const torch::Tensor& scales_t,
	const torch::Tensor& rotations,
	const torch::Tensor& rotations_r,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
	const float tan_fovx,
	const float tan_fovy,
    const torch::Tensor& dL_dout_color,
	const torch::Tensor& dL_dout_depth,
	const torch::Tensor& dL_dout_mask,
	const torch::Tensor& dL_dout_flow,
	const torch::Tensor& sh,
	const int degree,
	const int degree_t,
	const torch::Tensor& campos,
	const float timestamp,
	const float time_duration,
	const bool rot_4d,
	const int gaussian_dim,
	const bool force_sh_3d,
	const torch::Tensor& geomBuffer,
	const int R,
	const torch::Tensor& binningBuffer,
	const torch::Tensor& imageBuffer,
	const bool debug,
	const bool rgb_only,
	const std::array<bool, 5>& camera_grads)
{
  const c10::cuda::CUDAGuard guard(means3D.device());
  checkDevices(means3D, {background, out_means3D, radii, colors, flows_2d, opacities, ts, scales,
                         scales_t, rotations, rotations_r, cov3D_precomp, viewmatrix, projmatrix,
                         dL_dout_color, dL_dout_depth, dL_dout_mask, dL_dout_flow, sh, campos,
                         geomBuffer, binningBuffer, imageBuffer});
  const int P = means3D.size(0);
  const int H = dL_dout_color.size(1);
  const int W = dL_dout_color.size(2);

  int M = 0;
  if(sh.size(0) != 0)
  {
	M = sh.size(1);
  }
  //-------------------------------- Camera Pose Optimization - dL_dviewmatrix, dL_dtanfovx, dL_dtanfovy -----------------------------//
  const auto empty = torch::empty({0}, means3D.options());
  torch::Tensor dL_dtanfovx = camera_grads[0] ? torch::zeros({1}, means3D.options()) : empty;
  torch::Tensor dL_dtanfovy = camera_grads[1] ? torch::zeros({1}, means3D.options()) : empty;
  torch::Tensor dL_dviewmatrix = camera_grads[2] ? torch::zeros({4, 4}, means3D.options()) : empty;
  torch::Tensor dL_dprojmatrix = camera_grads[3] ? torch::zeros({4, 4}, means3D.options()) : empty;
  torch::Tensor dL_dcampos = camera_grads[4] ? torch::zeros({3}, means3D.options()) : empty;
  //---------------------------------------------------------------------------------------------------------------------------------//

  torch::Tensor dL_dmeans3D = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dmeans2D = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dcolors = torch::zeros({P, NUM_CHANNELS}, means3D.options());
  torch::Tensor dL_dflows = rgb_only ? empty : torch::zeros({P, 2}, means3D.options());
  torch::Tensor dL_dconic = torch::zeros({P, 2, 2}, means3D.options());
  torch::Tensor dL_dopacity = torch::zeros({P, 1}, means3D.options());
  torch::Tensor dL_dts = torch::zeros({P, 1}, means3D.options());
  torch::Tensor dL_dcov3D = torch::zeros({P, 6}, means3D.options());
  torch::Tensor dL_dsh = torch::zeros({P, M, 3}, means3D.options());
  torch::Tensor dL_dscales = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dscales_t = torch::zeros({P, 1}, means3D.options());
  torch::Tensor dL_drotations = torch::zeros({P, 4}, means3D.options());
  torch::Tensor dL_drotations_r = torch::zeros({P, 4}, means3D.options());

  if(P != 0)
  {
	  CudaRasterizer::Rasterizer::backward(P, degree, degree_t, M, R,
	  background.contiguous().data<float>(),
	  W, H,
	//   means3D.contiguous().data<float>(),
	  out_means3D.contiguous().data<float>(),
	  sh.contiguous().data<float>(),
	  colors.contiguous().data<float>(),
	  rgb_only ? nullptr : flows_2d.contiguous().data<float>(),
	  opacities.contiguous().data<float>(),
	  ts.contiguous().data<float>(),
	  scales.data_ptr<float>(),
	  scales_t.data_ptr<float>(),
	  scale_modifier,
	  rotations.data_ptr<float>(),
	  rotations_r.data_ptr<float>(),
	  cov3D_precomp.contiguous().data<float>(),
	  viewmatrix.contiguous().data<float>(),
	  projmatrix.contiguous().data<float>(),
	  campos.contiguous().data<float>(),
	  timestamp,
      time_duration,
      rot_4d,
      gaussian_dim,
      force_sh_3d,
	  tan_fovx,
	  tan_fovy,
	  radii.contiguous().data<int>(),
	  reinterpret_cast<char*>(geomBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(binningBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(imageBuffer.contiguous().data_ptr()),
	  dL_dout_color.contiguous().data<float>(),
	  rgb_only ? nullptr : dL_dout_depth.contiguous().data<float>(),
	  rgb_only ? nullptr : dL_dout_mask.contiguous().data<float>(),
	  rgb_only ? nullptr : dL_dout_flow.contiguous().data<float>(),
	  dL_dmeans2D.contiguous().data<float>(),
	  dL_dconic.contiguous().data<float>(),
	  dL_dopacity.contiguous().data<float>(),
	  dL_dcolors.contiguous().data<float>(),
	  dL_dmeans3D.contiguous().data<float>(),
	  dL_dcov3D.contiguous().data<float>(),
	  dL_dsh.contiguous().data<float>(),
	  rgb_only ? nullptr : dL_dflows.data_ptr<float>(),
	  dL_dts.contiguous().data<float>(),
	  dL_dscales.contiguous().data<float>(),
	  dL_dscales_t.contiguous().data<float>(),
	  dL_drotations.contiguous().data<float>(),
	  dL_drotations_r.contiguous().data<float>(),

	  camera_grads[0] ? dL_dtanfovx.data_ptr<float>() : nullptr,
	  camera_grads[1] ? dL_dtanfovy.data_ptr<float>() : nullptr,
	  camera_grads[2] ? dL_dviewmatrix.data_ptr<float>() : nullptr,
	  camera_grads[3] ? dL_dprojmatrix.data_ptr<float>() : nullptr,
	  camera_grads[4] ? dL_dcampos.data_ptr<float>() : nullptr,

	  debug);
  }

  return std::make_tuple(dL_dtanfovx, dL_dtanfovy, dL_dviewmatrix, dL_dprojmatrix, dL_dcampos,
  		dL_dmeans2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D,
        dL_dsh, dL_dflows, dL_dts, dL_dscales, dL_dscales_t, dL_drotations, dL_drotations_r);
}

torch::Tensor markVisible(
		torch::Tensor& means3D,
		torch::Tensor& viewmatrix,
		torch::Tensor& projmatrix)
{
  const c10::cuda::CUDAGuard guard(means3D.device());
  checkDevices(means3D, {viewmatrix, projmatrix});
  const int P = means3D.size(0);

  torch::Tensor present = torch::full({P}, false, means3D.options().dtype(at::kBool));

  if(P != 0)
  {
	CudaRasterizer::Rasterizer::markVisible(P,
		means3D.contiguous().data<float>(),
		viewmatrix.contiguous().data<float>(),
		projmatrix.contiguous().data<float>(),
		present.contiguous().data<bool>());
  }

  return present;
}