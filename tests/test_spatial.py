from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from preprocess.spatial import select_candidate, spatial_candidates


def rig(angles, counts):
    anchors = np.cumsum([0, *(count + 1 for count in counts)])
    yaw = np.interp(np.arange(anchors[-1] + 1), anchors, angles)
    return [dict(id=i, rotation=rotation.tolist(), is_true_image=int(i in anchors), height=11, width=37)
            for i, rotation in enumerate(Rotation.from_euler("y", yaw, degrees=True).as_matrix())]


def load(t, cam):
    shape = (cam["height"], cam["width"])
    rgb = np.full((*shape, 3), (t, cam["id"], 80), dtype=np.uint8)
    observed = np.ones(shape, dtype=bool)
    if not cam["is_true_image"]:
        observed[:, 10 + cam["id"] % 6:] = False
    hints = ~observed
    hints[:, -2:] = False
    return rgb, observed, hints


class SpatialTests(unittest.TestCase):
    def test_frozen_sweeps_retry_only_the_wide_gap_and_restore_camera_order(self):
        cameras = rig([0, 33, 70, 145], [8, 8, 8])
        calls = []

        def refine(video, observed, *, hints, spatial):
            self.assertTrue(spatial)
            self.assertEqual(video.shape, (13, 32, 64, 3))
            ids = video[:10, 0, 0, 1].tolist()
            calls.append(ids)
            for i, idx in enumerate(ids):
                seed, measured, weak = load(23, cameras[idx])
                np.testing.assert_array_equal(video[i, :11, :37], seed)
                np.testing.assert_array_equal(observed[i, :11, :37], measured)
                np.testing.assert_array_equal(hints[i, :11, :37], weak)
            for mask in (observed, hints):
                self.assertFalse(mask[10:].any() or mask[:, 11:].any() or mask[:, :, 37:].any())
            video[..., 2] = 200 + len(calls)
            return video

        stream = spatial_candidates(refine, cameras, 23, load)
        first = next(stream)
        self.assertEqual(calls, [list(range(10))])
        results = [first, *stream]
        self.assertEqual(calls, [list(range(10)), list(range(9, 19)), list(range(18, 28)), list(range(27, 17, -1))])
        self.assertEqual(len(results), 24)
        targets = [cam for cam in cameras if not cam["is_true_image"]]
        for (cam, candidates), target in zip(results, targets, strict=True):
            self.assertIs(cam, target)
            self.assertIsInstance(candidates, tuple)
            passes = (3, 4) if cam["id"] > 18 else (cam["id"] // 9 + 1,)
            for prediction, number in zip(candidates, passes, strict=True):
                self.assertEqual(prediction.shape, (11, 37, 3))
                self.assertEqual(prediction.dtype, np.uint8)
                self.assertTrue((prediction == (23, cam["id"], 200 + number)).all())

    def test_variable_lengths_and_shared_chunks_use_only_original_projections(self):
        cameras = rig([0, 12, 24, 36, 48, 60], [1, 3, 7, 15, 32])
        clips = []

        def refine(video, observed, *, hints, spatial):
            n = np.count_nonzero(observed[:, 0, 0])
            self.assertIn(len(video), (5, 9, 13, 17))
            self.assertTrue((video[..., 2] == 80).all())
            self.assertFalse((observed[n:] | hints[n:]).any())
            ids = video[:n, 0, 0, 1].tolist()
            clips.append(ids)
            self.assertTrue(cameras[ids[0]]["is_true_image"] and cameras[ids[-1]]["is_true_image"])
            self.assertFalse(any(cam["is_true_image"] for cam in cameras[ids[0] + 1:ids[-1]]))
            video[..., 2] = 191
            return video

        results = list(spatial_candidates(refine, cameras, 7, load))
        self.assertEqual([cam["id"] for cam, _ in results], [c["id"] for c in cameras if not c["is_true_image"]])
        for cam, (prediction,) in results:
            self.assertTrue((prediction == (7, cam["id"], 191)).all())
        self.assertEqual(len(clips), 7)
        for a, b in zip(clips[-3:-1], clips[-2:]):
            self.assertEqual(a[-4:-1], b[1:4])

    def test_weak_coverage_retries_without_counting_anchors_or_padding(self):
        cameras = rig([0, 10, 20], [1, 1])

        def sparse(t, cam):
            rgb, observed, hints = load(t, cam)
            if cam["id"] == 3:
                hints[:] = False
            return rgb, observed, hints

        results = spatial_candidates(lambda video, *a, **kw: video, cameras, 0, sparse)
        self.assertEqual([len(candidates) for _, candidates in results], [1, 2])

    def test_reject_missing_anchors_and_invalid_wan_outputs(self):
        cameras = rig([0, 10, 20], [2, 2])
        with self.assertRaisesRegex(ValueError, "real cameras"):
            list(spatial_candidates(None, cameras[1:], 3, load))
        with self.assertRaisesRegex(ValueError, "fully observed"):
            list(spatial_candidates(None, cameras, 3, lambda t, cam: load(t, cameras[1])))
        for invalid in (None, np.zeros((5, 32, 64, 3), np.float32), np.zeros((4, 32, 64, 3), np.uint8)):
            with self.assertRaisesRegex(RuntimeError, "Invalid Wan2.2 spatial output"):
                list(spatial_candidates(lambda *a, **kw: invalid, cameras, 3, load))

    def test_regional_choice_keeps_novel_detail_and_only_scores_supported_holes(self):
        rgb = np.full((7, 20, 3), 100, dtype=np.uint8)
        temporal = np.full_like(rgb, 106)
        observed = np.zeros(rgb.shape[:2], dtype=bool)
        observed[:, 0] = True
        hints = ~observed
        hints[:, -1] = False
        first, second = np.full_like(rgb, 103), np.full_like(rgb, 111)
        first[:, 10:] = 180
        first[:, 0] = second[:, -1] = 255
        selected, score = select_candidate(temporal, rgb, observed, hints, (first, second))
        self.assertEqual(selected.dtype, np.uint8)
        self.assertEqual(score.dtype, np.float32)
        self.assertEqual(score.shape, observed.shape)
        self.assertTrue(((0 <= score) & (score <= 1)).all())
        np.testing.assert_array_equal(selected[:, 0], rgb[:, 0])
        np.testing.assert_array_equal(selected[:, -1], temporal[:, -1])
        self.assertFalse(score[~hints].any())
        self.assertTrue((selected[:, 1:8] == 103).all() and (selected[:, 12:-1] == 111).all())
        self.assertGreater(score[3, 1], score[3, -2])
        self.assertGreater(score[3, -2], 0)

    def test_reject_conflicts_with_either_reference_and_displaced_edges(self):
        rgb = np.zeros((9, 15, 3), dtype=np.uint8)
        temporal = np.full_like(rgb, 253)
        hints = np.ones(rgb.shape[:2], dtype=bool)
        selected, score = select_candidate(temporal, rgb, ~hints, hints, (rgb, temporal))
        np.testing.assert_array_equal(selected, temporal)
        self.assertFalse(score.any())
        shifted = np.full_like(rgb, 3)
        shifted[:, 6, 0] = 255
        selected, score = select_candidate(rgb, rgb, ~hints, hints, (shifted,))
        self.assertFalse(score[:, 5:8].any())
        self.assertFalse(selected[:, 5:8].any())
        self.assertTrue((score[:, -1] > 0).all())

    def test_final_appearance_rejects_midpoints_between_conflicting_references(self):
        from PIL import Image
        from preprocess import views
        from utils.video_options import appearance_path

        targets = [dict(width=20, height=10, file_path=f"diffusion/frame_{i:05d}.png") for i in (1, 2)]
        observed = np.zeros((10, 20), bool)
        observed[:, :5] = True
        hints = ~observed
        hints[:, -1] = False
        seed = np.full((10, 20, 3), 100, np.uint8)
        seed[observed] = 23
        seed[~(observed | hints)] = 127
        pixels = np.flatnonzero(hints).astype(np.int32)
        links = np.stack((pixels, pixels + hints.size, np.ones_like(pixels)))

        for case, value, detail in (("midpoint", 142, 121), ("patch", 128, 114),
                                    ("channel", 116, 108), ("valid", 116, 108)):
            with self.subTest(case=case), TemporaryDirectory() as tmp:
                scene = Path(tmp)
                temporal = np.full_like(seed, value)
                temporal[observed] = 23
                candidate = np.full_like(seed, detail)
                if case == "patch":
                    # The center agrees exactly, but the other 24 hint pixels disagree.
                    temporal[5, 12] = 100
                    candidate[5, 12] = 104
                if case == "channel":
                    temporal[5, 12, 0] = 132
                    candidate[5, 12, 0] = 116
                selected, score = select_candidate(temporal, seed, observed, hints, (candidate,))
                self.assertTrue((score[hints] > 0).all())
                np.testing.assert_array_equal(selected[observed], seed[observed])
                for t in range(3):
                    folder = scene / f"preprocess/time_{t:04d}"
                    for subdir in ("temporal", "diffusion", "guidance", "spatial"):
                        (folder / subdir).mkdir(parents=True)
                    for cam in targets:
                        name = Path(cam["file_path"]).name
                        for subdir, rgb, mask in (("temporal", temporal, observed), ("diffusion", selected, observed),
                                                  ("guidance", seed, hints)):
                            Image.fromarray(np.dstack((rgb, mask.astype(np.uint8) * 255))).save(folder / subdir / name)
                        np.save((folder / "guidance" / name).with_suffix(".npy"), links)
                        Image.fromarray(np.rint(score * 255).astype(np.uint8)).save(folder / "spatial" / name)
                views.verify_appearance(scene, targets, 3, enhanced=True)
                for cam in targets:
                    path = scene / "preprocess/time_0001" / cam["file_path"]
                    with Image.open(appearance_path(path)) as image:
                        self.assertEqual(image.mode, "LA")
                        self.assertEqual(image.getpixel((12, 5)), (116 if case == "valid" else 0, 0))
                        self.assertFalse(np.asarray(image)[~hints].any())
                        if case == "channel":
                            self.assertGreater(image.getpixel((13, 5))[0], 0)

    def test_enhanced_verification_requires_aligned_saved_temporal_observations(self):
        from PIL import Image
        from preprocess import views

        with TemporaryDirectory() as tmp:
            scene = Path(tmp)
            folder = scene / "preprocess/time_0001"
            cam = dict(width=5, height=5, file_path="diffusion/view.png")
            for subdir in ("temporal", "guidance", "diffusion", "spatial"):
                (folder / subdir).mkdir(parents=True)
            measured = np.zeros((5, 5, 4), np.uint8)
            measured[:, 0] = (23, 23, 23, 255)
            Image.fromarray(measured).save(folder / cam["file_path"])
            hints = np.zeros_like(measured)
            hints[:, 1:] = (100, 100, 100, 255)
            Image.fromarray(hints).save(folder / "guidance/view.png")
            np.save(folder / "guidance/view.npy", np.array([[12], [37], [1]], np.int32))
            Image.new("L", (5, 5), 255).save(folder / "spatial/view.png")
            path = folder / "temporal/view.png"
            with self.assertRaisesRegex(FileNotFoundError, "temporal/view.png"):
                views._texture_candidates(scene, 1, cam, 3, enhanced=True)
            wrong_mask, wrong_rgb = measured.copy(), measured.copy()
            wrong_mask[0, 0, 3] = 0
            wrong_rgb[0, 0, 0] = 42
            for frame in (measured[:-1], wrong_mask, wrong_rgb):
                Image.fromarray(frame).save(path)
                with self.assertRaisesRegex(ValueError, "temporal/view.png"):
                    views._texture_candidates(scene, 1, cam, 3, enhanced=True)

    def test_enhanced_refiner_encodes_once_and_switches_prompts_on_the_same_transformer(self):
        import torch
        from preprocess import wan
        from tests.test_wan import tiny_adapter, tiny_pipeline

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with (TemporaryDirectory() as directory, patch.object(wan, "WAN_DIR", Path(directory)),
              patch.object(wan, "LORA_DIR", Path(directory))):
            tiny_pipeline().save_pretrained(directory)
            tiny_adapter(Path(directory))
            with (patch.object(wan, "load_component", wraps=wan.load_component) as components,
                  patch.object(wan.WanPipeline, "encode_prompt", autospec=True,
                               side_effect=wan.WanPipeline.encode_prompt) as encode):
                refine = wan.WanRefiner("cpu", enhanced=True)
            self.assertEqual([c.args[1] for c in components.call_args_list], ["text_encoder", "transformer", "vae"])
            encode.assert_called_once()
            temporal, spatial = encode.call_args.kwargs["prompt"]
            self.assertIn("fixed camera", temporal)
            self.assertIn("frozen", spatial)
        video = np.zeros((5, 32, 32, 3), dtype=np.uint8)
        observed = np.zeros(video.shape[:3], dtype=bool)
        observed[[0, -1]] = True
        with patch.object(refine.transformer, "forward", wraps=refine.transformer.forward) as forward:
            refine(video, observed, hints=~observed)
            refine(video, observed, hints=~observed, spatial=True)
        used = [call.kwargs["encoder_hidden_states"] for call in forward.call_args_list]
        self.assertEqual(len(used), 8)
        self.assertTrue(all(prompt is refine.prompt for prompt in used[:4]))
        self.assertTrue(all(prompt is refine.spatial_prompt for prompt in used[4:]))
        self.assertNotEqual(refine.prompt.data_ptr(), refine.spatial_prompt.data_ptr())


if __name__ == "__main__":
    unittest.main()
