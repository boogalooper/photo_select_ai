"""Regression tests for the installation/device-selection paths (no GPU required)."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
import subprocess
import sys
import unittest

from app.utils import nvidia
from app.tools import install_runtime as runtime, cuda_selftest
from app.analysis.face_insightface import InsightFaceAnalyzer
from app.core.config import load_config
# The pool tests do not read images or EXIF; allow source-tree tests without ExifRead.
try:
    import exifread
except ModuleNotFoundError:
    sys.modules.setdefault('exifread', SimpleNamespace())
from app.core.pipeline import AnalysisPipeline
from app.utils.hardware import HardwareInfo


class NvidiaDetectionTests(unittest.TestCase):
    def test_requires_successful_command_and_valid_gpu_output(self):
        with patch.object(nvidia.shutil, 'which', return_value='nvidia-smi'), patch.object(nvidia.subprocess, 'run') as run:
            for code, output, expected in (
                (0, 'NVIDIA GeForce RTX 5090, 591.44\n', 'NVIDIA GeForce RTX 5090, driver 591.44'),
                (1, 'NVIDIA GeForce RTX 5090, 591.44', None),
                (0, 'No devices were found', None),
                (0, 'NVIDIA GeForce RTX 5090, N/A', None),
                (0, '', None),
            ):
                with self.subTest(code=code, output=output):
                    run.return_value = SimpleNamespace(returncode=code, stdout=output)
                    self.assertEqual(nvidia.query_nvidia(), expected)
            run.side_effect = subprocess.TimeoutExpired('nvidia-smi', 5)
            self.assertIsNone(nvidia.query_nvidia())

    def test_missing_executable_is_cpu(self):
        with patch.object(nvidia.shutil, 'which', return_value=None), patch.object(nvidia.Path, 'is_file', return_value=False), patch.object(nvidia.subprocess, 'run') as run:
            self.assertIsNone(nvidia.query_nvidia())
            run.assert_not_called()

    def test_gpu_hardware_and_provider_are_both_required_for_ui(self):
        for gpu, providers, expected in ((None, ['CUDAExecutionProvider'], False), ('NVIDIA', ['CPUExecutionProvider'], False), ('NVIDIA', ['CUDAExecutionProvider', 'CPUExecutionProvider'], True)):
            self.assertEqual(HardwareInfo('CPU', 4, 16, gpu, providers).cuda_candidate, expected)


class RuntimeInstallTests(unittest.TestCase):
    def setUp(self):
        self.packages = set()
        self.installs = []
        self.removals = []
        self.fail_gpu = False
        def install(*args):
            self.installs.append(args)
            names = [a.split('==')[0] for a in args if '==' in a]
            if self.fail_gpu and 'onnxruntime-gpu' in names:
                self.packages.update(names)  # partial GPU wheel installation
                return 1
            self.packages.update(names)
            return 0
        def uninstall(*names):
            self.removals.append(names)
            self.packages.difference_update(names)
            return 0
        for name, value in (('installed', lambda name: name in self.packages), ('pip_install', install), ('uninstall', uninstall)):
            p = patch.object(runtime, name, side_effect=value)
            p.start(); self.addCleanup(p.stop)

    def test_cpu_forced_never_queries_or_installs_cuda(self):
        self.packages = {'onnxruntime-gpu', 'nvidia-cudnn-cu12', 'insightface'}
        with patch.object(runtime, 'query_nvidia') as query:
            self.assertEqual(runtime.install_ort('cpu'), 0)
            query.assert_not_called()
        self.assertEqual(self.packages, {'onnxruntime', 'insightface'})
        self.assertIn('--force-reinstall', self.installs[0])
        self.assertEqual(runtime.installed_kind(), 'cpu')

    def test_no_nvidia_auto_installs_cpu(self):
        with patch.object(runtime, 'query_nvidia', return_value=None):
            self.assertEqual(runtime.install_ort(), 0)
        self.assertEqual(self.packages, {'onnxruntime'})
        self.assertEqual(self.installs, [('--no-deps', 'onnxruntime==1.26.0')])

    def test_gpu_auto_switch_repairs_overlapping_ort_files(self):
        self.packages = {'onnxruntime'}
        with patch.object(runtime, 'query_nvidia', return_value='NVIDIA, driver 591.44'):
            self.assertEqual(runtime.install_ort(), 0)
        self.assertEqual(runtime.installed_kind(), 'cuda')
        self.assertIn('--force-reinstall', self.installs[-1])
        self.assertEqual(self.packages, {'onnxruntime-gpu', *(p.split('==')[0] for p in runtime.GPU_PACKAGES)})

    def test_failed_gpu_install_repairs_cpu_and_removes_partial_cuda(self):
        self.packages = {'onnxruntime'}
        self.fail_gpu = True
        with patch.object(runtime, 'query_nvidia', return_value='NVIDIA, driver 591.44'):
            self.assertEqual(runtime.install_ort(), 0)
        self.assertEqual(self.packages, {'onnxruntime'})
        self.assertIn('--force-reinstall', self.installs[-1])

    def test_runtime_kind_rejects_missing_or_conflicting_distributions(self):
        for names in (set(), {'onnxruntime', 'onnxruntime-gpu'}):
            self.packages = names
            with self.assertRaises(RuntimeError):
                runtime.installed_kind()


class CudaValidationTests(unittest.TestCase):
    def test_cuda_selftest_skips_without_driver(self):
        with patch.object(cuda_selftest, 'query_nvidia', return_value=None), patch.object(cuda_selftest, 'prepare_windows_cuda_dlls') as prepare:
            self.assertEqual(cuda_selftest.main(), 10)
            prepare.assert_not_called()

    def test_cuda_selftest_rejects_silent_cpu_fallback(self):
        session = Mock()
        session.get_providers.return_value = ['CPUExecutionProvider']
        ort = SimpleNamespace(InferenceSession=Mock(return_value=session))
        with self.assertRaisesRegex(RuntimeError, 'fell back to CPU'):
            cuda_selftest._run_model(ort, Path('detector.onnx'), (1, 3, 32, 32))
        session.run.assert_not_called()

    def test_cuda_selftest_executes_model_and_disables_silent_fallback(self):
        session = Mock()
        session.get_providers.return_value = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        session.get_inputs.return_value = [SimpleNamespace(name='input')]
        ort = SimpleNamespace(InferenceSession=Mock(return_value=session))
        cuda_selftest._run_model(ort, Path('detector.onnx'), (1, 3, 32, 32))
        session.disable_fallback.assert_called_once()
        session.run.assert_called_once()

    def test_cpu_job_does_not_preload_gpu_dlls(self):
        fake = SimpleNamespace(get_available_providers=lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'], preload_dlls=Mock())
        obj = InsightFaceAnalyzer.__new__(InsightFaceAnalyzer)
        obj._requested_provider = 'cpu'
        with patch.dict(sys.modules, {'onnxruntime': fake}), patch('app.analysis.face_insightface.prepare_windows_cuda_dlls') as prepare:
            self.assertIs(obj._load_ort(), fake)
            prepare.assert_not_called()
            fake.preload_dlls.assert_not_called()

    def test_auto_gpu_wheel_without_driver_selects_cpu(self):
        fake = SimpleNamespace(get_available_providers=lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'], preload_dlls=Mock())
        obj = InsightFaceAnalyzer.__new__(InsightFaceAnalyzer)
        obj._requested_provider = 'auto'; obj.message = Mock()
        with patch.dict(sys.modules, {'onnxruntime': fake}), patch('app.analysis.face_insightface.query_nvidia', return_value=None), patch('app.analysis.face_insightface.prepare_windows_cuda_dlls') as prepare:
            obj._load_ort()
            self.assertEqual(obj._requested_provider, 'cpu')
            prepare.assert_not_called()

    def test_saved_cuda_mode_falls_back_when_cpu_wheel_is_installed(self):
        config = load_config()
        config['analysis']['insightface_provider'] = 'cuda'
        config['analysis']['insightface_cuda_fallback_cpu'] = True
        config['portrait']['portrait_preference_enabled'] = False
        with patch.object(InsightFaceAnalyzer, '_load_ort', return_value=SimpleNamespace(get_available_providers=lambda: ['CPUExecutionProvider'])), patch.object(InsightFaceAnalyzer, '_activate') as activate:
            obj = InsightFaceAnalyzer(Path('models'), config)
        activate.assert_called_once_with('cpu')
        self.assertTrue(obj._cpu_fallback_used)


class PipelineDeviceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.cfg['runtime'].update(parallel_face_analysis=True, parallel_face_workers=4, gpu_memory_safe_mode=True)

    def test_explicit_cpu_ignores_saved_gpu_settings(self):
        self.cfg['analysis']['insightface_provider'] = 'cpu'
        pipeline = AnalysisPipeline(self.cfg)
        self.assertEqual(pipeline._parallel_face_workers(), 1)
        self.assertFalse(pipeline._gpu_memory_safe_mode())
        self.assertEqual(pipeline._group_gpu_recycle_every(), 0)

    def test_auto_cpu_creates_only_one_worker_and_disables_gpu_recycling(self):
        pipeline = AnalysisPipeline(self.cfg)
        analyzer = Mock(providers=['CPUExecutionProvider'])
        with patch('app.core.pipeline.create_face_analyzer', return_value=(analyzer, 'CPU')) as create:
            pool, backend = pipeline._create_analyzer_pool(self.cfg, 'primary')
            self.assertEqual(pool, [analyzer]); self.assertEqual(backend, 'CPU')
            self.assertEqual(create.call_count, 1)
            self.assertEqual(pipeline._secondary_face_workers(), 1)
            self.assertEqual(pipeline._group_gpu_recycle_every(), 0)
            pipeline._create_analyzer_pool(self.cfg, 'secondary')
            self.assertEqual(create.call_args.args[0]['analysis']['insightface_provider'], 'cpu')

    def test_gpu_pool_still_uses_configured_worker_count(self):
        pipeline = AnalysisPipeline(self.cfg)
        def make(*args, **kwargs):
            return Mock(providers=['CUDAExecutionProvider', 'CPUExecutionProvider']), 'CUDA'
        with patch('app.core.pipeline.create_face_analyzer', side_effect=make) as create:
            pool, _ = pipeline._create_analyzer_pool(self.cfg, 'primary')
        self.assertEqual(len(pool), 4)
        self.assertEqual(create.call_count, 4)
        self.assertTrue(pipeline._gpu_memory_safe_mode())

    def test_additional_cpu_fallback_does_not_create_mixed_pool(self):
        pipeline = AnalysisPipeline(self.cfg)
        gpu = Mock(providers=['CUDAExecutionProvider'])
        cpu = Mock(providers=['CPUExecutionProvider'])
        with patch('app.core.pipeline.create_face_analyzer', side_effect=[(gpu, 'CUDA'), (cpu, 'CPU')]):
            pool, _ = pipeline._create_analyzer_pool(self.cfg, 'primary')
        self.assertEqual(pool, [gpu]); cpu.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
