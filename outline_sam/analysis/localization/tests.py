"""Execution, source identity, clipping and interrupted-batch regression tests."""
import argparse, copy, json, pathlib, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from . import common, legacy
from .common import ROOT, digest, lock, read_json, write_json
from .pipeline import unpack_objects, validate, clip_to_canvas
import cv2
import numpy as np

class IntegrityTests(unittest.TestCase):
    def test_actual_new_code_and_frozen_source_have_distinct_truthful_hashes(self):
        source=ROOT/'analysis/localization_physical_corner.py'
        self.assertEqual(common.sha(source),digest(common.code_path('instances')))
        raw=legacy.module('localization_late_instance')
        self.assertEqual(raw.__frozen_source_sha256__,legacy.source_hash('localization_late_instance'))
        self.assertEqual(raw.Service().source,legacy.source_hash('localization_late_instance'))

    def test_photo_clip_keeps_the_fifth_corner(self):
        image=np.zeros((10,10,3),np.uint8)
        result,actions=clip_to_canvas(image,[dict(points=[[-2,2],[7,2],[9,9],[2,9]])])
        self.assertEqual(len(result[0]['points']),5)
        self.assertEqual(len(actions),1)
        validate(image,result,'EO')

    def test_gt_guard_blocks_before_inference(self):
        code=f'from {__package__}.common import install_inference_guard,ROOT; install_inference_guard(); open(ROOT/"outputs/localization_refine_20261201/gt.json")'
        result=subprocess.run([sys.executable,'-c',code],text=True,capture_output=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('may not read GT',result.stderr)

    def test_edited_weights_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'weight';path.write_bytes(b'original')
            config={'models':{'fixture':{'path':str(path),'sha256':digest(path)}}}
            with patch.object(common,'configuration',return_value=config),patch.object(common,'_checked_weights',{}):
                common.verify_resources()
                path.write_bytes(b'changed')
                with self.assertRaises(ValueError):common.verify_resources()

class InputAndOutputTests(unittest.TestCase):
    def test_triangle_and_clipped_pentagon_remain_valid(self):
        image = np.zeros((20, 20, 3), np.uint8)
        for points in ([[0, 0], [20, 0], [0, 20]], [[0, 0], [15, 0], [20, 5], [20, 20], [0, 20]]):
            validate(image, [dict(points=points)], "EO")

    def test_invalid_geometry_is_rejected_before_inference(self):
        image = np.zeros((20, 20, 3), np.uint8)
        for points in ([[0, 0], [2, 2]], [[0, 0], [5, 5], [0, 5], [5, 0]],
                       [[0, 0], [21, 0], [0, 20]], [[0, 0], [float("nan"), 0], [0, 20]]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                validate(image, [dict(points=points)], "IR")
        with self.assertRaises(ValueError):
            unpack_objects(dict(objects=[], shapes=[]))

    def test_bad_write_does_not_destroy_previous_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.json"
            write_json(path, {"original": True})
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                write_json(path, {"bad": float("nan")})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(path.parent.glob("*.tmp")), [])

    def test_concurrent_writer_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.lock"
            with lock(path):
                code = f"from {__package__}.common import lock\nimport sys\ntry:\n with lock(sys.argv[1]): pass\nexcept RuntimeError: sys.exit(19)"
                result = subprocess.run([sys.executable, "-c", code, str(path)], cwd="/tmp")
                self.assertEqual(result.returncode, 19)


class BatchRecoveryTests(unittest.TestCase):
    def test_interruption_resume_and_tamper_detection(self):
        from . import cli
        from . import pipeline as api
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image_dir = root / "data/test/EO/image"
            image_dir.mkdir(parents=True)
            points = [[0, 0], [10, 0], [10, 10], [0, 10]]
            data = {f"EO/test_{i:03d}": [dict(points=points)] for i in (1, 2)}
            for i in (1, 2):
                cv2.imwrite(str(image_dir / f"test_{i:03d}.jpg"), np.zeros((20, 20, 3), np.uint8))
            source = root / "input.json"
            write_json(source, data)
            args = argparse.Namespace(predictions=source, output=root / "outputs/run", split="test",
                                      keys=None, profile=None, threads=1)
            calls = []
            def fail_second(image, objects, modality, path, **kwargs):
                calls.append(path.stem)
                if path.stem == "test_002":
                    raise RuntimeError("simulated interruption")
                return copy.deepcopy(objects), dict(actions=[])
            with patch.object(cli, "ROOT", root), patch.object(cli, "execution_sources", return_value={"fixture": "1"}), patch.object(common, "verify_resources"):
                with patch.object(api, "refine", side_effect=fail_second), self.assertRaises(RuntimeError):
                    cli._batch(args)
                self.assertTrue((args.output / "records/EO_test_001.json").exists())
                self.assertFalse((args.output / "refined_test_all.json").exists())
                self.assertEqual(read_json(args.output / "batch.json")["status"], "incomplete")
                calls.clear()
                def succeed(image, objects, modality, path, **kwargs):
                    calls.append(path.stem)
                    return copy.deepcopy(objects), dict(actions=[])
                with patch.object(api, "refine", side_effect=succeed):
                    cli._batch(args)
                self.assertEqual(calls, ["test_002"])
                self.assertEqual(read_json(args.output / "refined_test_all.json"), data)
                record = args.output / "records/EO_test_001.json"
                corrupted = read_json(record)
                corrupted["trace"]["unverified"] = True
                write_json(record, corrupted)
                with patch.object(api, "refine", side_effect=AssertionError("must not run")), self.assertRaisesRegex(ValueError, "Corrupt or stale"):
                    cli._batch(args)
                write_json(source, {"EO/test_001": data["EO/test_001"]})
                with self.assertRaisesRegex(ValueError, "Resume identity changed"):
                    cli._batch(args)


class ImageRepairTests(unittest.TestCase):
    def test_same_counts_do_not_reuse_a_stale_geometry_score(self):
        from . import evaluate
        key = 'EO/train_0001'
        gt = {key: [dict(points=[[0, 0], [10, 0], [10, 10], [0, 10]])]}
        predicted = {key: [dict(points=[[0, 0], [5, 0], [5, 5], [0, 5]])]}
        stale = {key: dict(previous=dict(ng=1, np=1, iou=1., dice=1.,
                      tp={str(t): 1 for t in evaluate.THRESHOLDS}, per_gt=[1.]))}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            groups = root / 'data/supplement/train_groups.csv'
            groups.parent.mkdir(parents=True)
            groups.write_text('frame_id,group\ntrain_0001,fixture\n')
            args = argparse.Namespace(predictions=root/'new.json', output=root/'metrics.json')
            def source(path):
                if path.name == 'gt.json':return gt
                if path.name == 'per_image.json':return stale
                return predicted
            with patch.object(evaluate, 'ROOT', root), patch.object(evaluate, 'read', side_effect=source), patch.object(evaluate, 'sha', return_value='fixture'):
                evaluate._evaluate(args)
            self.assertAlmostEqual(read_json(args.output)['final']['iou'], .25)

    def test_foreground_loss_respects_holes_and_pixel_centers(self):
        from shapely.geometry import box
        from .instances import repair_foreground_area
        image = np.full((10, 10, 3), 100, np.uint8)
        ring = box(0, 0, 10, 10).difference(box(2, 2, 8, 8))
        self.assertEqual(repair_foreground_area(image, ring), 64)
        self.assertEqual(repair_foreground_area(image, box(0, 0, .1, 10)), 0)

    def test_unique_bright_camera_sliver_is_preserved(self):
        from .instances import repair_prune
        image = np.full((30, 30, 3), 100, np.uint8)
        objects = [dict(points=[[0, 0], [20, 0], [20, 1], [0, 1]]),
                   dict(points=[[0, 2], [20, 2], [20, 30], [0, 30]])]
        result, actions = repair_prune(image, objects)
        self.assertEqual(result, objects)
        self.assertFalse(actions)

    def test_background_clip_preserves_visible_pixels_and_concave_photo_edge(self):
        from shapely.geometry import Polygon
        from .instances import repair_clip_exterior, repair_foreground_area
        image = np.zeros((40, 40, 3), np.uint8)
        image[3:25, 3:25] = 100
        image[20:35, 3:35] = 100
        old = Polygon([[3, 3], [28, 3], [28, 35], [3, 35]])
        result, actions = repair_clip_exterior(image, [dict(points=list(old.exterior.coords)[:-1])])
        new = Polygon(result[0]['points'])
        self.assertTrue(actions)
        self.assertLess(new.area, old.area)
        self.assertEqual(repair_foreground_area(image, old.difference(new)), 0)
        self.assertLess(new.area, new.convex_hull.area)

    def test_repair_cache_tampering_is_rejected_before_loading_a_model(self):
        from .pipeline import RepairSAM
        image = np.zeros((10, 10, 3), np.uint8)
        service = RepairSAM()
        routes = dict(seeds=[], components=[dict(roi=[0, 0, 10, 10])])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'component_000.json'
            write_json(path, dict(repair_identity={'tampered': True}))
            with patch.object(service, 'identity', return_value={'valid': True}), patch.object(service, '_model', side_effect=AssertionError('must not load')):
                with self.assertRaisesRegex(ValueError, 'Invalid final repair'):
                    service.evidence(image, [], Path(folder) / 'image.jpg', folder, routes)

    def test_sam3_separator_uses_masks_even_when_initial_edges_move(self):
        from shapely.geometry import box
        from .instances import repair_model_shared_line
        masks = {0: dict(polygon=box(0, 0, 50, 100), quality=.99),
                 1: dict(polygon=box(50, 0, 100, 100), quality=.99)}
        planes = [repair_model_shared_line(0, 1, box(0, 0, a, 100), box(b, 0, 100, 100), dict(angle=0), masks)
                  for a, b in [(58, 47), (53, 42)]]
        for normal, position, evidence in planes:
            self.assertAlmostEqual(float(normal[0]), 1)
            self.assertAlmostEqual(position, 50)
            self.assertLess(evidence['line_residual'], 1e-6)

    def test_sam3_metadata_tampering_is_rejected(self):
        from .pipeline import SharedSAM3
        service = SharedSAM3()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'sam3.json'
            row = dict(identity={'valid': True}, records=[], archive_sha256='unused')
            row['payload_sha256'] = common.fingerprint(row)
            row['records'] = [dict(quality=1)]
            write_json(path, row)
            with patch.object(service, 'identity', return_value={'valid': True}), patch.object(service, '_load', side_effect=AssertionError('must not load')):
                with self.assertRaisesRegex(ValueError, 'Invalid SAM3'):
                    service.evidence(np.zeros((10, 10, 3), np.uint8), [], path, path, [])

    def test_touching_at_one_corner_does_not_hide_an_uncovered_seam(self):
        from . import pipeline
        image = np.full((140, 100, 3), [150, 100, 50], np.uint8)
        wrong = [dict(points=[[0, 0], [100, 0], [100, 80], [0, 60]]),
                 dict(points=[[0, 80], [100, 80], [100, 140], [0, 140]])]
        correct = [dict(points=[[0, 0], [100, 0], [100, 70], [0, 70]]),
                   dict(points=[[0, 70], [100, 70], [100, 140], [0, 140]])]
        with patch.object(pipeline._scene, 'rotation_refine__grid_hint', return_value=dict(angle=0)):
            self.assertEqual(pipeline.sam3_shared_routes(image, wrong), [0, 1])
            self.assertEqual(pipeline.sam3_shared_routes(image, correct), [])

    def test_confirmed_photo_neighbor_trims_only_an_oversized_owner(self):
        from shapely.geometry import Polygon, box
        from shapely.ops import unary_union
        from .instances import repair_verified_photo_ownership
        image = np.full((240, 800, 3), 100, np.uint8)
        polygons = [box(0, 0, 175, 60), box(100, 0, 200, 60)]
        polygons += [box(10 + 110 * n, 100, 110 + 110 * n, 160) for n in range(6)]
        objects = [dict(points=list(p.exterior.coords)[:-1]) for p in polygons]
        support = {1: dict(polygon=polygons[1], quality=.97, sam2_photo=True)}
        result, actions = repair_verified_photo_ownership(image, objects, support)
        repaired = [Polygon(o['points']) for o in result]
        self.assertEqual(len(actions), 1)
        self.assertEqual(len(result), len(objects))
        self.assertEqual(repaired[0].intersection(repaired[1]).area, 0)
        self.assertEqual(unary_union(polygons).symmetric_difference(unary_union(repaired)).area, 0)
        support[1]['sam2_photo'] = False
        self.assertFalse(repair_verified_photo_ownership(image, objects, support)[1])
        support[1]['sam2_photo'] = True
        objects[0]['points'] = list(box(0, 0, 125, 60).exterior.coords)[:-1]
        self.assertFalse(repair_verified_photo_ownership(image, objects, support)[1])


if __name__ == "__main__":
    unittest.main()
