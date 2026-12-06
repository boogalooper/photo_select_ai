from __future__ import annotations

from time import monotonic
import logging
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from app import __version__
from app.analysis.rejects import SHARPNESS_DEFAULTS, REJECT_OPTIONS_DEFAULTS, REJECT_RANGES, reject_settings
from app.paths import ROOT
from app.core.config import UI_STATE_VERSION, load_ui_state, merged_config, save_ui_state
from app.core.pipeline import AnalysisPipeline, CancelledError
from app.core.scanner import count_supported_photos
from app.gui.tooltip import ToolTip
from app.gui.app_icon import prepare_taskbar, set_window_icon
from app.utils.hardware import detect_hardware
from app.xmp.writer import red_label_value, yellow_label_value, reject_label_value, existing_label_policy

CACHE_LIMITS = {"256 МБ": 256, "512 МБ": 512, "1 ГБ": 1024, "2 ГБ": 2048, "5 ГБ": 5120, "Без ограничения": 0}

LABEL_POLICIES = {"update": "Обновлять метки действий", "preserve": "Сохранять существующие"}


REJECT_SHARPNESS_PRESETS = {
    "Только явный смаз": SHARPNESS_DEFAULTS,
    "Стандартная": {"face_sharpness": 0.24, "eye_sharpness": 0.32, "preview_sharpness": 0.06},
    "Строгая": {"face_sharpness": 0.30, "eye_sharpness": 0.38, "preview_sharpness": 0.075},
}


REJECT_SENSITIVITY_LABELS = {
    "obvious": "Только явные дефекты",
    "standard": "Стандартная",
    "strict": "Строгая",
}
REJECT_PERCENT_KEYS = {"relative_sharpness_drop", "group_defective_fraction"}
REJECT_PRESET_KEYS = {"expression_preset", "exposure_preset"}


SERIES_PROFILES: dict[str, dict[str, object]] = {
    "Сбалансированный": {
        "dbscan_distance": 0.27,
        "dbscan_min_samples": 2,
        "segment_merge_distance": 0.32,
        "min_confirmed_frames": 2,
        "confirm_det_thresh": 0.45,
        "confirm_face_min_pct": 0.05,
        "no_face_tolerance": 3,
        "gap": 12.0,
        "name_gap": 5,
        "cross_merge_seconds": 45.0,
        "cross_merge_distance": 0.30,
        "min_frames": 2,
        "det_thresh": 0.25,
        "det_size": 640,
        "face_min_pct": 0.05,
    },
    "Меньше повторов": {
        "dbscan_distance": 0.27,
        "dbscan_min_samples": 2,
        "segment_merge_distance": 0.34,
        "min_confirmed_frames": 2,
        "confirm_det_thresh": 0.45,
        "confirm_face_min_pct": 0.05,
        "no_face_tolerance": 3,
        "gap": 12.0,
        "name_gap": 5,
        "cross_merge_seconds": 60.0,
        "cross_merge_distance": 0.32,
        "min_frames": 2,
        "det_thresh": 0.25,
        "det_size": 640,
        "face_min_pct": 0.05,
    },
    "Строже к случайным кадрам": {
        "dbscan_distance": 0.27,
        "dbscan_min_samples": 2,
        "segment_merge_distance": 0.32,
        "min_confirmed_frames": 3,
        "confirm_det_thresh": 0.50,
        "confirm_face_min_pct": 0.08,
        "no_face_tolerance": 3,
        "gap": 12.0,
        "name_gap": 5,
        "cross_merge_seconds": 45.0,
        "cross_merge_distance": 0.30,
        "min_frames": 2,
        "det_thresh": 0.25,
        "det_size": 640,
        "face_min_pct": 0.05,
    },
    "Чувствительнее к сложным лицам": {
        "dbscan_distance": 0.28,
        "dbscan_min_samples": 2,
        "segment_merge_distance": 0.33,
        "min_confirmed_frames": 2,
        "confirm_det_thresh": 0.40,
        "confirm_face_min_pct": 0.03,
        "no_face_tolerance": 4,
        "gap": 16.0,
        "name_gap": 6,
        "cross_merge_seconds": 60.0,
        "cross_merge_distance": 0.31,
        "min_frames": 2,
        "det_thresh": 0.20,
        "det_size": 800,
        "face_min_pct": 0.03,
    },
}
SERIES_CUSTOM = "Пользовательский"

PORTRAIT_REPEAT_MODES = {
    "Обычный — RED на каждую серию": "off",
    "Один ребёнок / разные позы — лучший RED + позы YELLOW": "best_red_pose_yellow",
}
PORTRAIT_REPEAT_CODES = {value: label for label, value in PORTRAIT_REPEAT_MODES.items()}

PREFERENCE_MODEL_MODES = {
    "Публичная FBP": "public",
    "Моя модель": "personal",
    "Публичная FBP + моя модель": "combined",
}
PREFERENCE_MODEL_CODES = {value: label for label, value in PREFERENCE_MODEL_MODES.items()}

def _available_preference_model_labels(personal_available: bool) -> tuple[str, ...]:
    if personal_available:
        return tuple(PREFERENCE_MODEL_MODES)
    return (PREFERENCE_MODEL_CODES["public"],)

def _normalize_preference_model_label(value: object, personal_available: bool) -> str:
    raw = str(value or "public").strip()
    if raw in PREFERENCE_MODEL_MODES:
        code = PREFERENCE_MODEL_MODES[raw]
    else:
        code = raw.lower() if raw.lower() in PREFERENCE_MODEL_CODES else "public"
    if code in {"personal", "combined"} and not personal_available:
        code = "public"
    return PREFERENCE_MODEL_CODES.get(code, PREFERENCE_MODEL_CODES["public"])

PORTRAIT_MODE_HELP = 'Обычный выбор даёт один лучший кадр каждой серии. В режиме разных поз программа связывает близкие серии одного человека, отмечает лучший кадр красным, а удачные дубли с заметно отличающейся позой — жёлтым. Метод разделения серий выбирается отдельно.'
PROFILE_HELP = '«Сбалансированный» подходит для обычной съёмки. «Меньше повторов» чаще объединяет соседние фрагменты одного человека. «Строже к случайным кадрам» усиливает проверку лиц в DBSCAN. «Чувствительнее к сложным лицам» помогает находить дальние и частично закрытые лица. Выбор профиля заменяет ручные параметры серий и детектора.'
PEOPLE_HELP = 'От 2 до 80 лиц. По умолчанию 4. Укажите минимальный состав группы, включая взрослых. Для пар поставьте 2. Если значение завышено, программа может пропустить небольшую группу или кадры с плохо видимыми лицами.'
RESERVE_HELP = 'При выборе лучших кадров программа ищет дубли, где можно взять удачное лицо для замены на основном снимке. Такие кадры отмечаются жёлтым. Поля «от» и «до» задают число дополнительных кадров на одну серию.'
MIN_EXTRAS_HELP = 'От 0 до 5. По умолчанию 1. При 0 программа выбирает только дубли, полезные для замены лиц. При большем минимуме она добирает доступные резервные кадры, даже если на основном снимке всё хорошо. Минимум должен быть не выше максимума.'
MAX_EXTRAS_HELP = 'От 0 до 5. По умолчанию 3. Ограничивает общее количество жёлтых меток в одной серии, включая доноров лиц. Например, при диапазоне от 0 до 2 программа выберет до двух полезных дублей. При максимуме 0 установите и минимум 0.'
GAZE_HELP = 'Дополнительно проверяет направление взгляда у людей на лучших групповых кадрах. При прочих равных предпочтение получают кадры без явно отведённых взглядов. Если данных мало, проверка может охватить больше дублей и занять дополнительное время. Открытость глаз оценивается отдельно.'
TURN_HELP = 'От 0 до 90°. По умолчанию 40°. Чем больше значение, тем больший поворот в сторону или наклон вверх и вниз допускается при выборе основного кадра. 0 отключает эту проверку. Наклон к плечу не учитывается. Для метки брака углы задаются отдельно в разделе «Брак».'


class MainWindow(tk.Tk):
    def __init__(self, config: dict, initial_folder: str | None = None):
        prepare_taskbar()
        super().__init__()
        self.app_icon_loaded = set_window_icon(self)
        self.title(f"Photo Select AI v{__version__} — портреты и группы")
        # Group quick-start has two additional option rows.  Use a taller
        # default on normal desktop displays, but never force the window beyond
        # the usable height of a smaller screen.
        screen_h = max(600, int(self.winfo_screenheight()))
        window_h = max(560, min(800, screen_h - 100))
        self.geometry(f"1160x{window_h}")
        self.minsize(900, min(600, window_h))
        self.base_config = config
        self.state_data = load_ui_state()
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.cancel_event = threading.Event()
        self._folder_check_after: str | None = None
        self._folder_check_token = 0
        self._folder_is_valid = False
        self._folder_photo_count = 0
        self._numeric_specs: list[tuple[tk.Variable, str, float, float]] = []
        self._applying_profile = False
        # Widgets are grouped by applicability so the UI can visibly disable
        # settings that do not affect the current mode/algorithm.
        self._dbscan_only_widgets: list[tk.Widget] = []
        self._sequential_only_widgets: list[tk.Widget] = []
        self._camera_attention_option_widgets: list[tk.Widget] = []
        self._camera_attention_detector_widgets: list[tk.Widget] = []
        self._yellow_option_widgets: list[tk.Widget] = []
        self._custom_red_widgets: list[tk.Widget] = []
        self._custom_yellow_widgets: list[tk.Widget] = []
        self._custom_reject_widgets: list[tk.Widget] = []
        self._cuda_candidate: bool | None = None
        self._gpu_control_widgets: list[tk.Widget] = []
        self._parallel_face_option_widgets: list[tk.Widget] = []
        self._gpu_memory_safe_option_widgets: list[tk.Widget] = []
        self._gpu_secondary_worker_widgets: list[tk.Widget] = []
        self._portrait_boundary_guard_option_widgets: list[tk.Widget] = []
        self._portrait_repeat_option_widgets: list[tk.Widget] = []
        self._portrait_repeat_basic_option_widgets: list[tk.Widget] = []

        def saved(name: str, default):
            return self.state_data.get(name, default)

        self.folder_var = tk.StringVar(value=initial_folder or saved("folder", ""))
        saved_mode = str(saved("mode", config.get("runtime", {}).get("mode", "portrait"))).lower()
        self.mode_var = tk.StringVar(value=saved_mode if saved_mode in {"portrait", "group"} else "portrait")
        self.preview_var = tk.IntVar(value=int(saved("preview", config["preview"]["portrait_long_edge"])))
        self.group_preview_var = tk.IntVar(value=int(saved("group_preview", config["preview"].get("group_long_edge", 3200))))
        self.choose_var = tk.BooleanVar(value=saved("choose_best", True))
        self.reject_var = tk.BooleanVar(value=saved("mark_rejects", False))
        reject_thresholds = reject_settings(config.get("rejects"), tolerant=True)
        previous_preset = saved("reject_sharpness_preset", "")
        if previous_preset not in REJECT_SHARPNESS_PRESETS:
            previous_preset = min(
                REJECT_SHARPNESS_PRESETS,
                key=lambda name: sum(
                    (reject_settings({key: saved(f"reject_{key}", reject_thresholds[key])}, tolerant=True)[key] - threshold) ** 2
                    for key, threshold in REJECT_SHARPNESS_PRESETS[name].items()
                ),
            )
        self.reject_sharpness_preset_var = tk.StringVar(value=previous_preset)
        self.reject_label_var = tk.StringVar(value=saved("reject_label", config["xmp"].get("reject_label", "Review")))
        self.reject_option_vars = {}
        self._reject_dependent_widgets = []
        for key, default in REJECT_OPTIONS_DEFAULTS.items():
            value = reject_thresholds[key]
            # UI state stores percentages as percentages and translated preset labels.
            if key in REJECT_PERCENT_KEYS:
                value *= 100
            elif key in REJECT_PRESET_KEYS:
                value = REJECT_SENSITIVITY_LABELS[value]
            candidate = saved(f"reject_option_{key}", value)
            if isinstance(default, bool):
                var = tk.BooleanVar(value=candidate if isinstance(candidate, bool) else value)
            elif key in REJECT_PRESET_KEYS:
                var = tk.StringVar(value=candidate if candidate in REJECT_SENSITIVITY_LABELS.values() else value)
            else:
                try:
                    candidate = float(candidate)
                    lo, hi = REJECT_RANGES[key]
                    factor = 100 if key in REJECT_PERCENT_KEYS else 1
                    if not lo * factor <= candidate <= hi * factor:
                        candidate = value
                except (TypeError, ValueError):
                    candidate = value
                var = tk.DoubleVar(value=candidate)
            self.reject_option_vars[key] = var
        self.scheme_var = tk.StringVar(value=saved("scheme", config["xmp"]["scheme"]))
        default_policy = existing_label_policy(config)
        self.label_policy_var = tk.StringVar(value=LABEL_POLICIES.get(
            saved("existing_label_policy", default_policy), LABEL_POLICIES[default_policy]))
        self.custom_red_var = tk.StringVar(value=saved("custom_red", config["xmp"]["custom_red"]))
        self.custom_yellow_var = tk.StringVar(value=saved("custom_yellow", config["xmp"].get("custom_yellow", "Second")))
        self._preset_label_vars = {role: tk.StringVar() for role in ("red", "yellow", "reject")}
        self.group_find_candidates_var = tk.BooleanVar(value=bool(saved("group_find_candidates", config.get("group", {}).get("find_headswap_candidates", True))))
        self.group_max_extra_var = tk.IntVar(value=int(saved("group_max_extra", config.get("group", {}).get("max_extra_candidates", 3))))
        self.group_min_extra_var = tk.IntVar(value=int(saved("group_min_extra", config.get("group", {}).get("min_extra_candidates", 1))))
        self.group_head_turn_var = tk.DoubleVar(value=float(saved("group_head_turn", config.get("group", {}).get("max_head_turn_deg", 40.0))))
        self.group_min_people_var = tk.IntVar(value=int(saved("group_min_people", config.get("group", {}).get("min_people", 4))))
        self.group_det_size_var = tk.IntVar(value=int(saved("group_det_size", config.get("analysis", {}).get("insightface_det_size_group", 1024))))
        self.group_det_thresh_var = tk.DoubleVar(value=float(saved("group_det_thresh", config.get("analysis", {}).get("insightface_det_thresh_group", 0.22))))
        self.group_min_face_pct_var = tk.DoubleVar(value=float(saved("group_min_face_pct", config.get("group", {}).get("min_track_face_fraction", 0.00035) * 100.0)))
        self.group_camera_attention_var = tk.BooleanVar(value=bool(saved("group_camera_attention", config.get("group", {}).get("camera_attention_enabled", False))))
        self.group_camera_attention_shortlist_var = tk.IntVar(value=int(saved("group_camera_attention_shortlist", config.get("group", {}).get("camera_attention_shortlist", 5))))
        self.group_camera_attention_preview_var = tk.IntVar(value=int(saved("group_camera_attention_preview", config.get("group", {}).get("camera_attention_preview_long_edge", 4800))))
        self.group_camera_attention_det_size_var = tk.IntVar(value=int(saved("group_camera_attention_det_size", config.get("group", {}).get("camera_attention_det_size", 1280))))
        self.group_camera_attention_min_eye_px_var = tk.DoubleVar(value=float(saved("group_camera_attention_min_eye_px", config.get("group", {}).get("camera_attention_min_eye_px", 14.0))))
        self.provider_var = tk.StringVar(value=saved("insightface_provider", config["analysis"].get("insightface_provider", "auto")))
        self.cuda_algo_var = tk.StringVar(value=saved("cuda_conv_algo", config["analysis"].get("insightface_cuda_conv_algo", "HEURISTIC")))
        self.cuda_fallback_var = tk.BooleanVar(value=bool(saved("cuda_fallback", config["analysis"].get("insightface_cuda_fallback_cpu", True))))
        limit = saved("cache_limit", "1 ГБ")
        self.cache_limit_var = tk.StringVar(value=limit if str(limit) in CACHE_LIMITS else "1 ГБ")
        saved_workers = saved("cpu_workers", config.get("runtime", {}).get("cpu_workers", 2))
        try:
            saved_workers = int(saved_workers)
        except (TypeError, ValueError):
            saved_workers = 2
        self.cpu_workers_var = tk.IntVar(value=max(1, min(8, saved_workers or 2)))
        self.parallel_face_analysis_var = tk.BooleanVar(value=bool(saved("parallel_face_analysis", config.get("runtime", {}).get("parallel_face_analysis", False))))
        saved_parallel_workers = saved("parallel_face_workers", config.get("runtime", {}).get("parallel_face_workers", 2))
        try:
            saved_parallel_workers = int(saved_parallel_workers)
        except (TypeError, ValueError):
            saved_parallel_workers = 2
        self.parallel_face_workers_var = tk.IntVar(value=max(2, min(4, saved_parallel_workers)))
        self.gpu_memory_safe_mode_var = tk.BooleanVar(value=bool(saved(
            "gpu_memory_safe_mode", config.get("runtime", {}).get("gpu_memory_safe_mode", True)
        )))
        try:
            saved_mem_limit = float(saved(
                "gpu_session_mem_limit_gb", config.get("runtime", {}).get("gpu_session_mem_limit_gb", 6.0)
            ))
        except (TypeError, ValueError):
            saved_mem_limit = 6.0
        self.gpu_session_mem_limit_gb_var = tk.DoubleVar(value=max(3.0, min(16.0, saved_mem_limit)))
        try:
            saved_secondary_workers = int(saved(
                "group_secondary_face_workers", config.get("runtime", {}).get("group_secondary_face_workers", 2)
            ))
        except (TypeError, ValueError):
            saved_secondary_workers = 2
        self.group_secondary_face_workers_var = tk.IntVar(value=max(1, min(4, saved_secondary_workers)))
        try:
            saved_recycle = int(saved(
                "group_gpu_recycle_every", config.get("runtime", {}).get("group_gpu_recycle_every", 8)
            ))
        except (TypeError, ValueError):
            saved_recycle = 8
        self.group_gpu_recycle_every_var = tk.IntVar(value=max(0, min(50, saved_recycle)))

        # Series / identity.
        self.gap_var = tk.DoubleVar(value=float(saved("gap", config["series"]["max_gap_seconds"])))
        self.name_gap_var = tk.IntVar(value=int(saved("name_gap", config["series"]["max_filename_gap"])))
        self.min_frames_var = tk.IntVar(value=int(saved("min_frames", config["series"]["min_frames"])))
        self.series_algorithm_var = tk.StringVar(value=saved("series_algorithm", config["series"].get("portrait_algorithm", "dbscan")))
        self.sequential_similarity_var = tk.DoubleVar(value=float(saved("sequential_similarity", config["series"].get("portrait_same_person_similarity", 0.42))))
        self.sequential_confirm_frames_var = tk.IntVar(value=int(saved("sequential_confirm_frames", config["series"].get("portrait_break_confirm_frames", 2))))
        self.dbscan_distance_var = tk.DoubleVar(value=float(saved("dbscan_distance", config["series"].get("portrait_dbscan_distance", 0.27))))
        self.dbscan_min_samples_var = tk.IntVar(value=int(saved("dbscan_min_samples", config["series"].get("portrait_dbscan_min_samples", 2))))
        self.segment_merge_distance_var = tk.DoubleVar(value=float(saved("segment_merge_distance", config["series"].get("portrait_segment_merge_distance", 0.32))))
        self.min_confirmed_frames_var = tk.IntVar(value=int(saved("min_confirmed_frames", config["series"].get("portrait_min_confirmed_frames", 2))))
        self.confirm_det_thresh_var = tk.DoubleVar(value=float(saved("confirm_det_thresh", config["series"].get("portrait_confirm_det_thresh", 0.45))))
        self.confirm_face_min_pct_var = tk.DoubleVar(value=float(saved("confirm_face_min_pct", config["series"].get("portrait_confirm_min_face_fraction", 0.0005) * 100.0)))
        self.cross_merge_seconds_var = tk.DoubleVar(value=float(saved("cross_merge_seconds", config["series"].get("portrait_cross_block_merge_seconds", 45.0))))
        self.cross_merge_distance_var = tk.DoubleVar(value=float(saved("cross_merge_distance", config["series"].get("portrait_cross_block_merge_distance", 0.30))))
        self.no_face_tolerance_var = tk.IntVar(value=int(saved("no_face_tolerance", config["series"].get("portrait_no_face_tolerance", 3))))
        self.portrait_boundary_guard_var = tk.BooleanVar(value=bool(saved("portrait_boundary_guard", config["series"].get("portrait_boundary_guard_enabled", False))))
        self.portrait_boundary_guard_window_var = tk.IntVar(value=int(saved("portrait_boundary_guard_window", config["series"].get("portrait_boundary_guard_window", 4))))
        self.portrait_boundary_guard_min_evidence_var = tk.IntVar(value=int(saved("portrait_boundary_guard_min_evidence", config["series"].get("portrait_boundary_guard_min_evidence", 2))))
        self.portrait_boundary_guard_distance_var = tk.DoubleVar(value=float(saved("portrait_boundary_guard_distance", config["series"].get("portrait_boundary_guard_min_centroid_distance", 0.16))))
        self.portrait_boundary_guard_margin_var = tk.DoubleVar(value=float(saved("portrait_boundary_guard_margin", config["series"].get("portrait_boundary_guard_min_identity_margin", 0.10))))
        self.det_thresh_var = tk.DoubleVar(value=float(saved("insightface_det_thresh", config["analysis"].get("insightface_det_thresh", 0.25))))
        self.det_size_portrait_var = tk.IntVar(value=int(saved("det_size_portrait", config["analysis"].get("insightface_det_size_portrait", 640))))
        self.face_min_pct_var = tk.DoubleVar(value=float(saved("face_min_pct", config["analysis"].get("face_min_fraction", 0.0005) * 100.0)))

        # Selection / repeated poses.
        p = config["portrait"]
        saved_repeat_mode = str(saved("repeat_pose_mode", p.get("repeat_pose_mode", "off")))
        if saved_repeat_mode in PORTRAIT_REPEAT_MODES:
            repeat_mode_label = saved_repeat_mode
        else:
            repeat_mode_label = PORTRAIT_REPEAT_CODES.get(saved_repeat_mode.lower(), PORTRAIT_REPEAT_CODES["off"])
        self.repeat_pose_mode_var = tk.StringVar(value=repeat_mode_label)
        self.repeat_pose_max_series_gap_var = tk.IntVar(value=int(saved("repeat_pose_max_series_gap", p.get("repeat_pose_max_series_gap", 3))))
        self.repeat_pose_max_seconds_var = tk.DoubleVar(value=float(saved("repeat_pose_max_seconds", p.get("repeat_pose_max_seconds", 180.0))))
        self.repeat_pose_min_evidence_var = tk.IntVar(value=int(saved("repeat_pose_min_evidence", p.get("repeat_pose_min_evidence", 2))))
        self.repeat_pose_distance_var = tk.DoubleVar(value=float(saved("repeat_pose_distance", p.get("repeat_pose_max_centroid_distance", 0.24))))
        self.repeat_pose_pair_similarity_var = tk.DoubleVar(value=float(saved("repeat_pose_pair_similarity", p.get("repeat_pose_min_pair_similarity", 0.68))))
        self.repeat_pose_vote_fraction_var = tk.DoubleVar(value=float(saved("repeat_pose_vote_fraction", p.get("repeat_pose_min_vote_fraction", 0.65))))
        self.repeat_pose_cohesion_var = tk.DoubleVar(value=float(saved("repeat_pose_cohesion", p.get("repeat_pose_min_cohesion", 0.78))))
        self.repeat_pose_margin_var = tk.DoubleVar(value=float(saved("repeat_pose_margin", p.get("repeat_pose_min_margin", 0.035))))
        self.repeat_pose_max_yellows_var = tk.IntVar(value=int(saved("repeat_pose_max_yellows", p.get("repeat_pose_max_yellows", 3))))
        self.repeat_pose_min_pose_frames_var = tk.IntVar(value=int(saved("repeat_pose_min_pose_frames", p.get("repeat_pose_min_pose_frames", 2))))
        self.repeat_pose_min_head_conf_var = tk.DoubleVar(value=float(saved("repeat_pose_min_head_conf", p.get("repeat_pose_min_head_confidence", 0.30))))
        self.repeat_pose_yaw_delta_var = tk.DoubleVar(value=float(saved("repeat_pose_yaw_delta", p.get("repeat_pose_min_yaw_delta_deg", 20.0))))
        self.repeat_pose_pitch_delta_var = tk.DoubleVar(value=float(saved("repeat_pose_pitch_delta", p.get("repeat_pose_min_pitch_delta_deg", 16.0))))
        self.repeat_pose_center_shift_var = tk.DoubleVar(value=float(saved("repeat_pose_center_shift", p.get("repeat_pose_min_center_shift", 0.11))))
        self.repeat_pose_scale_change_var = tk.DoubleVar(value=float(saved("repeat_pose_scale_change", p.get("repeat_pose_min_scale_change", 0.32))))
        self.eye_threshold_var = tk.DoubleVar(value=float(saved("eye_threshold", config["analysis"]["eye_open_threshold"])))
        self.personal_preference_model_path = (
            ROOT
            / "models" / "personal_preference" / "personal_preference.onnx"
        )
        self.personal_preference_available = self.personal_preference_model_path.is_file()
        saved_preference_model = saved(
            "portrait_preference_model",
            config.get("analysis", {}).get("portrait_preference_model", "public"),
        )
        preference_model_label = _normalize_preference_model_label(
            saved_preference_model, self.personal_preference_available
        )
        self.portrait_preference_model_var = tk.StringVar(value=preference_model_label)

        self.series_profile_var = tk.StringVar(value=SERIES_CUSTOM)
        self.series_profile_desc_var = tk.StringVar()

        self._started_at = None
        self._processed = 0
        self._analysis_rate = 0.0
        self.timing_var = tk.StringVar(value="Время  00:00:00     •     За всё время  — кадр/с     •     Основной анализ  — кадр/с")
        self.cache_info = tk.StringVar()
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_text_var = tk.StringVar(value="0.0%")
        self.status_var = tk.StringVar(value="Готово")
        self.folder_status_var = tk.StringVar(value="Выберите папку съёмки")
        self.hardware_var = tk.StringVar(value="Определение оборудования...")
        self._last_gui_progress = 0.0

        self._closing = False
        self._build()
        self._last_numbers = {id(v): v.get() for v in vars(self).values()
                              if isinstance(v, (tk.IntVar, tk.DoubleVar))}
        self.series_algorithm_var.trace_add("write", lambda *_: self._apply_context_states())
        self.portrait_boundary_guard_var.trace_add("write", lambda *_: self._apply_context_states())
        self.repeat_pose_mode_var.trace_add("write", lambda *_: self._apply_context_states())
        self.group_camera_attention_var.trace_add("write", lambda *_: self._apply_context_states())
        self.group_find_candidates_var.trace_add("write", lambda *_: self._apply_context_states())
        self.scheme_var.trace_add("write", lambda *_: self._apply_context_states())
        self.parallel_face_analysis_var.trace_add("write", lambda *_: self._apply_context_states())
        self.gpu_memory_safe_mode_var.trace_add("write", lambda *_: self._apply_context_states())
        self.provider_var.trace_add("write", lambda *_: self._apply_context_states())
        self._apply_context_states()
        for key, var in self.reject_option_vars.items():
            if key.endswith("_enabled"):
                var.trace_add("write", lambda *_: self._update_reject_widgets())
        self._update_reject_widgets()
        self.series_profile_var.set(self._infer_series_profile())
        self._update_profile_descriptions()
        self._install_profile_traces()
        self.folder_var.trace_add("write", lambda *_: self._schedule_folder_validation())
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(50, self._poll_events)
        self.after(100, self._schedule_folder_validation)
        threading.Thread(target=self._detect_hardware, daemon=True).start()

    def _build(self):
        root = ttk.Frame(self)
        root.pack(fill="both", expand=True)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        # The shoot controls stay accessible while the user changes criteria.
        palette = "#202a38"
        rail = tk.Frame(root, bg=palette, padx=16, pady=18)
        rail.grid(row=0, column=0, sticky="ns")
        tk.Label(rail, text="Photo Select AI", bg=palette, fg="white",
                 font=("Segoe UI", 15, "bold")).pack(anchor="w", pady=(0, 24))

        def heading(text):
            tk.Label(rail, text=text, bg=palette, fg="#c1d0e2",
                     font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(8, 6))

        heading("Тип съёмки")
        for value, caption in (("portrait", "Портреты"), ("group", "Группы")):
            tk.Radiobutton(rail, text=caption, variable=self.mode_var, value=value, command=lambda: self._show_page("Работа"),
                           indicatoron=False, anchor="w", padx=12, pady=6,
                           bg=palette, fg="white", selectcolor="#375b85",
                           activebackground="#324359", activeforeground="white",
                           relief="flat", overrelief="ridge", borderwidth=1,
                           highlightbackground=palette, highlightcolor="#9fcaff",
                           font=("Segoe UI", 10)).pack(fill="x", pady=2)

        heading("Действия")
        for variable, caption in ((self.choose_var, "Выбирать лучшие дубли"),
                                  (self.reject_var, "Помечать брак")):
            action = tk.Checkbutton(rail, text=caption, variable=variable, anchor="w",
                           bg=palette, fg="white", selectcolor="#31455c",
                           activebackground=palette, activeforeground="white",
                           highlightbackground=palette, highlightcolor="#9fcaff",
                           font=("Segoe UI", 10))
            action.pack(fill="x", pady=2)
            ToolTip(action, (
                "Выбирает основной кадр и, если задано, дополнительные дубли. При включённой пометке брака отбракованные кадры исключаются из выбора основного."
                if variable is self.choose_var else
                "Ищет дефекты по критериям раздела «Брак». Можно запускать отдельно или вместе с отбором. В группах полезный донор лица может получить жёлтую метку."
            ))

        panel = ttk.Frame(root, padding=8)
        panel.grid(row=0, column=1, sticky="nsew")
        panel.rowconfigure(0, weight=1)
        panel.columnconfigure(0, weight=1)
        self.pages = {}
        self.current_page = tk.StringVar(value="Работа")

        def navigation(title, page):
            self.pages[title] = page
            tk.Radiobutton(rail, text=title, variable=self.current_page, value=title,
                           command=lambda: self._show_page(title), indicatoron=False,
                           anchor="w", padx=12, pady=4, bg=palette, fg="white",
                           selectcolor="#375b85", activebackground="#324359",
                           activeforeground="white", relief="flat",
                           highlightbackground=palette, highlightcolor="#9fcaff",
                           font=("Segoe UI", 10)).pack(fill="x", pady=1)

        work = ttk.Frame(panel, padding=(12, 8))
        ttk.Separator(rail).pack(fill="x", pady=(12, 5))
        self.pages["Работа"] = work
        work.columnconfigure(0, weight=1)
        work.rowconfigure(4, weight=1)
        ttk.Label(work, text="Папка съёмки", font=("Segoe UI", 14, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        self.folder_entry = ttk.Entry(work, textvariable=self.folder_var)
        self.folder_entry.grid(row=1, column=0, sticky="ew", padx=(0, 8))
        self.browse_btn = ttk.Button(work, text="Выбрать папку…", command=self._browse)
        self.browse_btn.grid(row=1, column=1)
        ToolTip(self.folder_entry, "Подкаталоги съёмки анализируются автоматически.")
        ttk.Label(work, textvariable=self.folder_status_var).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(4, 10))
        quick = ttk.LabelFrame(work, text="Параметры задания", padding=(8, 4))
        quick.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        portrait = ttk.Frame(quick)
        group = ttk.Frame(quick)
        self._combo_row(portrait, 0, "Выбор дублей", self.repeat_pose_mode_var,
                        tuple(PORTRAIT_REPEAT_MODES), PORTRAIT_MODE_HELP)
        self._combo_row(portrait, 1, "Профиль серий", self.series_profile_var,
                        tuple(SERIES_PROFILES) + (SERIES_CUSTOM,), PROFILE_HELP,
                        command=self._on_series_profile_selected)
        ttk.Label(group, text="Минимум лиц").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(group, from_=2, to=80, width=4, textvariable=self.group_min_people_var).grid(row=0, column=1, padx=6)
        ttk.Checkbutton(group, text="Резервные дубли", variable=self.group_find_candidates_var).grid(row=0, column=2)
        for col, label, variable, minimum in ((3, "от", self.group_min_extra_var, 0),
                                               (5, "до", self.group_max_extra_var, 0)):
            caption = ttk.Label(group, text=label)
            caption.grid(row=0, column=col)
            count = ttk.Spinbox(group, from_=minimum, to=5, width=3, textvariable=variable)
            count.grid(row=0, column=col + 1, padx=4)
            self._yellow_option_widgets.extend((caption, count))
        ttk.Checkbutton(group, text="Учитывать взгляд в камеру", variable=self.group_camera_attention_var).grid(
            row=1, column=0, columnspan=4, sticky="w", pady=3)

        for row, column, tip in (
            (0, 0, PEOPLE_HELP), (0, 1, PEOPLE_HELP), (0, 2, RESERVE_HELP),
            (0, 3, MIN_EXTRAS_HELP), (0, 4, MIN_EXTRAS_HELP), (0, 5, MAX_EXTRAS_HELP), (0, 6, MAX_EXTRAS_HELP),
            (1, 0, GAZE_HELP),
        ):
            for widget in group.grid_slaves(row=row, column=column):
                ToolTip(widget, tip)

        def show_job_options(*_):
            for mode, frame in (("portrait", portrait), ("group", group)):
                if self.mode_var.get() == mode:
                    frame.grid(row=0, column=0, sticky="w")
                else:
                    frame.grid_remove()

        self.mode_var.trace_add("write", show_job_options)
        show_job_options()
        self._measurements = []
        self._job_mode = ""
        history_frame = ttk.LabelFrame(work, padding=5)
        bar = ttk.Frame(history_frame)
        history_frame.configure(labelwidget=bar)
        ttk.Label(bar, text="Ход анализа").pack(side="left", padx=(0, 12))
        ttk.Button(bar, text="Копировать журнал", command=self._copy_history).pack(side="left")
        self.copy_times = ttk.Button(bar, text="Копировать замеры", command=self._copy_times, state="disabled")
        self.copy_times.pack(side="left", padx=4)
        self.copy_notice = ttk.Label(bar, text="")
        self.copy_notice.pack(side="left")
        self._notice_timer = None
        history_frame.grid(row=4, column=0, columnspan=2, sticky="nsew")
        history_frame.columnconfigure(0, weight=1)
        history_frame.rowconfigure(0, weight=1)
        self.history = tk.Text(history_frame, wrap="word", height=5, width=30,
                               font=("Segoe UI", 10), state="disabled", padx=8, pady=6, exportselection=False, takefocus=True)
        self.history.bind("<Button-1>", lambda e: self.history.focus_set(), add="+")
        self.history.bind("<Control-KeyPress>", self._history_key)
        self.history.bind("<<Copy>>", self._copy_selection)
        self.history.bind("<<SelectAll>>", self._select_history)
        self.history_menu = tk.Menu(self.history, tearoff=False)
        self.history_menu.add_command(label="Копировать", command=self._copy_selection)
        self.history_menu.add_command(label="Выделить всё", command=self._select_history)
        self.history_menu.add_command(label="Копировать журнал", command=self._copy_history)
        self.history.bind("<Button-3>", self._history_popup)
        scroll = ttk.Scrollbar(history_frame, command=self.history.yview)
        self.history.configure(yscrollcommand=scroll.set)
        self.history.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        heading("Настройки")
        for title, sections in (
            ("Анализ портретов", (("Отбор дублей", self._build_portrait_options),
                                  ("Пригодность кадра", self._build_choice_tab),
                                  ("Детектор лиц", self._build_portrait_detector_advanced))),
            ("Анализ групп", (("Отбор и дубли", self._build_group_options),
                              ("Лица и взгляд", self._build_group_advanced))),
            ("Метод разделения серий", (("", self._build_series_method_settings),)),
            ("Брак", (("", self._build_reject_settings),)),
            ("Метки Adobe", (("", self._build_label_settings),)),
            ("Общие / GPU", (("", self._build_runtime_advanced),)),
        ):
            page, content = self._scrollable_settings(panel)
            navigation(title, page)
            ttk.Label(content, text=title, font=("Segoe UI", 15, "bold")).pack(anchor="w", pady=(0, 8))
            for caption, build in sections:
                if caption:
                    ttk.Label(content, text=caption, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(10, 4))
                section = ttk.Frame(content)
                section.pack(fill="x")
                build(section)
            if title == "Общие / GPU":
                ttk.Button(content, text="Восстановить все рекомендуемые настройки",
                           command=self._reset_defaults).pack(anchor="w", pady=10)
        self._show_page("Работа")

        footer = ttk.Frame(root, padding=(14, 8))
        footer.grid(row=1, column=0, columnspan=2, sticky="ew")
        footer.columnconfigure(0, weight=1)
        ttk.Label(footer, textvariable=self.status_var, wraplength=640).grid(row=0, column=0, sticky="w")
        self.cancel_btn = ttk.Button(footer, text="Отмена", command=self._cancel, state="disabled")
        self.cancel_btn.grid(row=0, column=2, padx=6)
        self.start_btn = ttk.Button(footer, text="Начать анализ", command=self._start, state="disabled", padding=(14, 6))
        self.start_btn.grid(row=0, column=3)
        ttk.Progressbar(footer, variable=self.progress_var, maximum=100).grid(
            row=1, column=0, columnspan=3, sticky="ew", pady=(6, 3))
        ttk.Label(footer, textvariable=self.progress_text_var, anchor="e").grid(row=1, column=3, sticky="e")
        timing = ttk.Label(footer, textvariable=self.timing_var)
        timing.grid(row=2, column=0, columnspan=4, sticky="w")
        ToolTip(timing, "За всё время — с начала задания, включая подготовку, отбор и запись меток. Основной анализ — средняя с начала анализа лиц до конца этого этапа. Обе скорости включают кадры из кэша. Повторные проверки лиц не увеличивают число кадров.")
        ttk.Label(footer, textvariable=self.hardware_var, wraplength=800).grid(row=3, column=0, columnspan=4, sticky="w")

    def _build_portrait_options(self, tab):
        tab.columnconfigure(1, weight=1)
        row = 0

        row = self._combo_row(
            tab,
            row,
            "режим выбора:",
            self.repeat_pose_mode_var,
            tuple(PORTRAIT_REPEAT_MODES),
            PORTRAIT_MODE_HELP,
        )
        row = self._combo_row(
            tab,
            row,
            "профиль параметров серий:",
            self.series_profile_var,
            tuple(SERIES_PROFILES) + (SERIES_CUSTOM,),
            PROFILE_HELP,
            command=self._on_series_profile_selected,
        )
        ttk.Label(tab, textvariable=self.series_profile_desc_var, wraplength=720).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 8))

    def _build_group_options(self, tab):
        tab.columnconfigure(0, weight=1)
        groups = ttk.LabelFrame(tab, text="Групповой отбор", padding=7)
        groups.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(4, 6))
        ttk.Label(
            groups,
            text="Перед сравнением дублей по модели предпочтений проверяются открытость глаз, положение головы, резкость и техническое качество.",
            wraplength=820,
        ).grid(row=0, column=0, columnspan=7, sticky="w", pady=(0, 4))
        ttk.Label(groups, text="Мин. лиц в группе:").grid(row=1, column=0, sticky="w", pady=1)
        e2 = ttk.Entry(groups, textvariable=self.group_min_people_var, width=5)
        e2.grid(row=1, column=1, sticky="w", padx=(4, 16), pady=1)
        ToolTip(e2, PEOPLE_HELP)
        ToolTip(groups.grid_slaves(row=1, column=0)[0], PEOPLE_HELP)
        ttk.Label(groups, text="YELLOW мин/макс:").grid(row=1, column=2, sticky="w", pady=1)
        emin = ttk.Entry(groups, textvariable=self.group_min_extra_var, width=3)
        emin.grid(row=1, column=3, sticky="w", padx=(4, 2), pady=1)
        emax = ttk.Entry(groups, textvariable=self.group_max_extra_var, width=3)
        emax.grid(row=1, column=4, sticky="w", padx=(2, 0), pady=1)
        ToolTip(groups.grid_slaves(row=1, column=2)[0], MIN_EXTRAS_HELP + "\n\n" + MAX_EXTRAS_HELP)
        ToolTip(emin, MIN_EXTRAS_HELP)
        ToolTip(emax, MAX_EXTRAS_HELP)
        self._yellow_option_widgets.extend([emin, emax])
        self._yellow_option_widgets.extend([w for w in groups.grid_slaves(row=1) if int(w.grid_info().get("column", 0)) >= 2])
        c1 = ttk.Checkbutton(groups, text="Искать YELLOW / резервные дубли", variable=self.group_find_candidates_var)
        c1.grid(row=2, column=0, columnspan=5, sticky="w", pady=(3, 0))
        self.group_find_candidates_check = c1
        ToolTip(c1, RESERVE_HELP)
        c2 = ttk.Checkbutton(
            groups,
            text="Учитывать взгляд в камеру — финальная проверка лучших дублей",
            variable=self.group_camera_attention_var,
        )
        c2.grid(row=3, column=0, columnspan=7, sticky="w", pady=(4, 0))
        self.group_camera_attention_check = c2
        ToolTip(c2, GAZE_HELP)
        ttk.Label(groups, text="Допустимый поворот / наклон головы, °:").grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))
        head_turn = ttk.Spinbox(groups, from_=0, to=90, increment=5, textvariable=self.group_head_turn_var, width=5)
        head_turn.grid(row=4, column=3, columnspan=2, sticky="w", pady=(4, 0))
        ToolTip(head_turn, TURN_HELP)
        ToolTip(groups.grid_slaves(row=4, column=0)[0], TURN_HELP)
        self._numeric_specs.append((self.group_head_turn_var, "Допустимый поворот головы", 0.0, 90.0))

    def _build_reject_settings(self, tab):
        tab.columnconfigure(0, weight=1)
        v = self.reject_option_vars
        ttk.Label(tab, text=("Эти критерии применяются только при действии «Помечать брак». "
                            "Они не меняют оценки пригодности дублей. Брак не может быть основным кадром, "
                            "но в группах может пригодиться как донор лица."),
                  wraplength=640).pack(anchor="w", pady=(0, 7))

        def section(title):
            frame = ttk.LabelFrame(tab, text=title, padding=7)
            frame.pack(fill="x", pady=(0, 6))
            frame.columnconfigure(0, minsize=224)
            frame.columnconfigure(3, weight=1)
            return frame

        def check(frame, row, key, label, tip, dependencies=()):
            widget = ttk.Checkbutton(frame, text=label, variable=v[key])
            widget.grid(row=row, column=0, columnspan=2, sticky="w", pady=3)
            ToolTip(widget, tip)
            if dependencies:
                self._reject_dependent_widgets.append((tuple(dependencies), [widget]))
            return row + 1

        def dependent(frame, row, keys, build):
            end = build()
            self._reject_dependent_widgets.append((tuple(keys), self._grid_row_widgets(frame, row)))
            return end

        def spin(frame, row, key, label, step, tip, dependencies=()):
            lo, hi = REJECT_RANGES[key]
            factor = 100 if key in REJECT_PERCENT_KEYS else 1
            return dependent(frame, row, dependencies, lambda: self._spin_row(
                frame, row, label, v[key], lo * factor, hi * factor, step, tip))

        sharp = section("Резкость")
        row = check(sharp, 0, "sharpness_enabled", "Нерезкость", "Проверка резкости лица, глаз и кадра без лиц.")
        row = dependent(sharp, row, ("sharpness_enabled",), lambda: self._combo_row(
            sharp, row, "Чувствительность:", self.reject_sharpness_preset_var,
            tuple(REJECT_SHARPNESS_PRESETS), "«Только явный смаз» — наиболее мягкая проверка. «Стандартная» — отбраковывает больше нерезких кадров. «Строгая» — наиболее требовательна к резкости."))
        row = check(sharp, row, "size_normalization_enabled", "Учитывать размер лица",
                    "Для лиц размером не менее 96 пикселей по короткой стороне дополнительно измеряется резкость при приведении к этому размеру. "
                    "Может защитить кадр от ложной отбраковки, не увеличивает маленькие лица.", ("sharpness_enabled",))
        row = check(sharp, row, "relative_sharpness_enabled", "Сравнивать резкость с соседними дублями",
                    "Сравнивает резкость с минимум двумя соседними дублями того же человека при сходном масштабе, положении головы и открытых глазах.", ("sharpness_enabled",))
        spin(sharp, row, "relative_sharpness_drop", "Снижение резкости, %:", 5,
             "По умолчанию 40%. Лицо и глаза должны потерять больше указанной доли резкости по сравнению с типичным значением соседних дублей. Чем выше процент, тем реже срабатывает эта проверка.",
             ("sharpness_enabled", "relative_sharpness_enabled"))

        eyes = section("Глаза")
        row = check(eyes, 0, "closed_eyes_enabled", "Закрытые глаза", "Оба глаза ниже порога при надёжных опорных точках.")
        spin(eyes, row, "closed_eyes_threshold", "Порог открытости:", .01,
             "Чем выше порог, тем больше кадров с прищуром может считаться браком.", ("closed_eyes_enabled",))

        head = section("Положение головы")
        row = check(head, 0, "head_turn_enabled", "Сильный поворот / наклон головы", "Углы учитываются только при надёжной оценке позы.")
        for key, label in (("portrait_yaw_deg", "Поворот в портретах, °:"),
                           ("group_yaw_deg", "Поворот в группах, °:"), ("pitch_deg", "Наклон вверх / вниз, °:")):
            row = spin(head, row, key, label, 1, "При надёжной оценке позы лицо считается проблемным, когда угол достигает порога в любую сторону. Чем выше значение, тем более сильный поворот или наклон допускается.", ("head_turn_enabled",))

        expr = section("Мимика")
        row = check(expr, 0, "expression_enabled", "Неудачное выражение лица", "Учитывает мимику и оценку выбранной модели предпочтений. Дефект подтверждается сравнением с более удачными дублями того же человека.")
        dependent(expr, row, ("expression_enabled",), lambda: self._combo_row(
            expr, row, "Чувствительность:", v["expression_preset"], tuple(REJECT_SENSITIVITY_LABELS.values()),
            "«Только явные дефекты» — существенное отставание от удачных дублей. «Стандартная» — умеренная чувствительность. «Строгая» — учитывает менее выраженные дефекты. Требуются надёжная оценка модели предпочтений и минимум два совпадающих дубля."))

        exposure = section("Экспозиция")
        row = check(exposure, 0, "overexposure_enabled", "Пересвет лица", "Доля почти белых пикселей и высокая средняя яркость центральной области лица.")
        row = check(exposure, row, "underexposure_enabled", "Недодержка лица", "Доля почти чёрных пикселей и низкая средняя яркость центральной области лица.")
        dependent(exposure, row, ("overexposure_enabled|underexposure_enabled",), lambda: self._combo_row(
            exposure, row, "Чувствительность:", v["exposure_preset"], tuple(REJECT_SENSITIVITY_LABELS.values()),
            "Оценка яркости центральной области лица по превью. «Только явные дефекты» — сильные нарушения экспозиции; «Стандартная» и «Строгая» выявляют менее выраженные нарушения. Фон не учитывается. Проверка экспериментальная."))

        group = section("Групповые фотографии")
        spin(group, 0, "group_defective_fraction", "Лиц с дефектами, %:", 5,
             "По умолчанию 40%. Например, для 10 лиц достаточно 4 с дефектами. Каждое лицо учитывается один раз. Чем выше процент, тем больше проблемных лиц требуется для отбраковки кадра.")
        ttk.Button(tab, text="Восстановить настройки брака", command=self._reset_reject_settings).pack(anchor="w", pady=(4, 8))

    def _update_reject_widgets(self):
        for dependencies, widgets in self._reject_dependent_widgets:
            enabled = all(any(self.reject_option_vars[k].get() for k in dep.split("|")) for dep in dependencies)
            self._set_widgets_enabled(widgets, enabled)

    def _reject_inactive_keys(self):
        v = self.reject_option_vars
        if not self.reject_var.get():
            return set(REJECT_OPTIONS_DEFAULTS)
        inactive = set()
        for enabled, children in (
            ("sharpness_enabled", ("size_normalization_enabled", "relative_sharpness_enabled", "relative_sharpness_drop")),
            ("relative_sharpness_enabled", ("relative_sharpness_drop",)),
            ("closed_eyes_enabled", ("closed_eyes_threshold",)),
            ("head_turn_enabled", ("portrait_yaw_deg", "group_yaw_deg", "pitch_deg")),
            ("expression_enabled", ("expression_preset",)),
        ):
            if not v[enabled].get():
                inactive.update(children)
        if not (v["overexposure_enabled"].get() or v["underexposure_enabled"].get()):
            inactive.add("exposure_preset")
        if self.mode_var.get() == "portrait":
            inactive.update(("group_defective_fraction", "group_yaw_deg"))
        else:
            inactive.add("portrait_yaw_deg")
        return inactive

    def _reject_config(self):
        result = dict(REJECT_SHARPNESS_PRESETS[self.reject_sharpness_preset_var.get()])
        labels = {label: key for key, label in REJECT_SENSITIVITY_LABELS.items()}
        inactive = self._reject_inactive_keys()
        for key, var in self.reject_option_vars.items():
            try:
                value = var.get()
                if key in REJECT_PERCENT_KEYS:
                    value /= 100
                elif key in REJECT_PRESET_KEYS:
                    value = labels[value]
                result[key] = reject_settings({key: value})[key]
            except (tk.TclError, KeyError, ValueError, TypeError):
                if key not in inactive:
                    raise
                result[key] = REJECT_OPTIONS_DEFAULTS[key]
        return result

    def _reset_reject_settings(self, save=True):
        c = self.base_config
        limits = reject_settings(c.get("rejects"), tolerant=True)
        preset = min(REJECT_SHARPNESS_PRESETS, key=lambda name: sum(
            (limits[k] - threshold) ** 2 for k, threshold in REJECT_SHARPNESS_PRESETS[name].items()))
        self.reject_sharpness_preset_var.set(preset)
        for key, var in self.reject_option_vars.items():
            value = limits[key]
            if key in REJECT_PERCENT_KEYS:
                value *= 100
            elif key in REJECT_PRESET_KEYS:
                value = REJECT_SENSITIVITY_LABELS[value]
            var.set(value)
        if save:
            self.status_var.set("Настройки брака восстановлены")
            self._save_current_ui_state()

    def _build_label_settings(self, tab):
        row = 0
        row = self._combo_row(
            tab,
            row,
            "Схема цветовых меток:",
            self.scheme_var,
            ("bridge", "lightroom", "custom"),
            "Рекомендуется: bridge для Adobe Bridge (RED = Select), lightroom для стандартной схемы Lightroom (RED = Red). custom — если вы переименовали цветовые метки.",
        )
        custom_red_row = row
        row = self._entry_row(
            tab,
            row,
            "Название красной метки:",
            self.custom_red_var,
            "Название красной метки определяется схемой. При custom введите точное название из настроек Adobe.",
        )
        self._custom_red_widgets.extend(self._grid_row_widgets(tab, custom_red_row))
        custom_yellow_row = row
        row = self._entry_row(
            tab,
            row,
            "Название жёлтой метки:",
            self.custom_yellow_var,
            "Название жёлтой метки определяется схемой. При custom введите точное название из настроек Adobe.",
        )
        self._custom_yellow_widgets.extend(self._grid_row_widgets(tab, custom_yellow_row))
        reject_row = row
        row = self._entry_row(
            tab, row, "Название метки брака:", self.reject_label_var,
            "Синяя метка: Review в Bridge, Blue в Lightroom. При custom введите точное название из настроек Adobe.",
        )
        self._custom_reject_widgets.extend(self._grid_row_widgets(tab, reject_row))
        self._combo_row(
            tab, row, "Существующие метки:", self.label_policy_var,
            tuple(LABEL_POLICIES.values()),
            "Обновлять метки действий — записать результат, затем удалить старые метки включённых действий с остальных кадров. "
            "На выбранных кадрах другие метки могут быть заменены. Сохранять существующие — "
            "не удалять и не заменять никакие цветовые метки; новые ставятся только на кадры без метки. "
            "Рейтинг, ключевые слова и настройки обработки не очищаются.",
        )

    def _build_choice_tab(self, tab):
        tab.columnconfigure(1, weight=1)
        row = 0
        ttk.Label(
            tab,
            text=(
                "При отборе учитываются открытость глаз, резкость и "
                "техническое качество. Сильный поворот может быть причиной брака при включённой проверке в разделе «Брак». Затем пригодные кадры "
                "сравниваются по выбранной модели предпочтений. Если её оценка недостаточно надёжна, "
                "используется встроенная оценка качества лица."
            ),
            wraplength=790,
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 10)); row += 1
        ttk.Label(
            tab,
            text="Модель оценки лиц выбирается в разделе «Общие / GPU».",
            wraplength=790,
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 8)); row += 1
        row = self._section(tab, row, "Пригодность")
        row = self._spin_row(
            tab, row, "Порог открытых глаз:", self.eye_threshold_var, 0.20, 0.85, 0.01,
            "Рекомендуется: 0.45–0.60; по умолчанию 0.52. Чем выше порог, тем строже проверка прищура при выборе дублей. Для метки брака действует отдельный порог в разделе «Брак»."
        )
        ttk.Label(
            tab,
            text="Минимальная резкость глаз и лица, а также техническое качество проверяются по встроенным порогам перед сравнением по модели предпочтений.",
            wraplength=790,
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(8, 0))

    def _show_page(self, title):
        for other, page in self.pages.items():
            if other != title:
                page.grid_remove()
        self.pages[title].grid(row=0, column=0, sticky="nsew")
        self.current_page.set(title)
        if title == "Общие / GPU" and hasattr(self, "clear_cache_btn"):
            self._refresh_cache()

    def _scrollable_settings(self, parent):
        host = ttk.Frame(parent)
        host.rowconfigure(0, weight=1)
        host.columnconfigure(0, weight=1)

        canvas = tk.Canvas(host, highlightthickness=0, borderwidth=0, takefocus=False)
        scrollbar = ttk.Scrollbar(host, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set, yscrollincrement=18)
        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")

        content = ttk.Frame(canvas, padding=12)
        window_id = canvas.create_window((0, 0), window=content, anchor="nw")

        def update_scrollregion(_event=None):
            bbox = canvas.bbox("all")
            if bbox:
                canvas.configure(scrollregion=bbox)

        def fit_content_width(event):
            canvas.itemconfigure(window_id, width=max(1, int(event.width)))
            update_scrollregion()

        content.bind("<Configure>", update_scrollregion, add="+")
        canvas.bind("<Configure>", fit_content_width, add="+")

        # Bind after the page has been fully populated (via after_idle), so the
        # mouse wheel works over labels, entries, spinboxes and checkbuttons as
        # well as over the empty canvas background.  Returning "break" also
        # prevents a Spinbox under the pointer from changing its value while
        # the user merely wants to scroll the settings page.
        self.after_idle(lambda c=canvas, f=content: self._bind_scroll_wheel_tree(f, c))
        canvas.bind("<MouseWheel>", lambda e, c=canvas: self._scroll_canvas_wheel(e, c), add="+")
        canvas.bind("<Button-4>", lambda e, c=canvas: self._scroll_canvas_wheel(e, c), add="+")
        canvas.bind("<Button-5>", lambda e, c=canvas: self._scroll_canvas_wheel(e, c), add="+")
        return host, content

    def _bind_scroll_wheel_tree(self, widget: tk.Misc, canvas: tk.Canvas):
        try:
            widget.bind("<MouseWheel>", lambda e, c=canvas: self._scroll_canvas_wheel(e, c), add="+")
            widget.bind("<Button-4>", lambda e, c=canvas: self._scroll_canvas_wheel(e, c), add="+")
            widget.bind("<Button-5>", lambda e, c=canvas: self._scroll_canvas_wheel(e, c), add="+")
            for child in widget.winfo_children():
                self._bind_scroll_wheel_tree(child, canvas)
        except tk.TclError:
            pass

    @staticmethod
    def _scroll_canvas_wheel(event, canvas: tk.Canvas):
        if not canvas.winfo_exists() or not canvas.winfo_ismapped():
            return None
        if getattr(event, "num", None) == 4:
            units = -3
        elif getattr(event, "num", None) == 5:
            units = 3
        else:
            delta = int(getattr(event, "delta", 0) or 0)
            if delta == 0:
                return None
            # Windows normally reports +/-120 per wheel notch; high-resolution
            # touchpads may report smaller values, so always move at least one
            # unit in the requested direction.
            steps = max(1, abs(delta) // 120)
            units = -steps if delta > 0 else steps
        canvas.yview_scroll(units, "units")
        return "break"

    def _build_series_method_settings(self, parent):
        ttk.Label(
            parent,
            text=("В обоих режимах кадры сначала собираются в блоки по времени и номерам файлов. "
                  "В портретном режиме серии уточняются по лицу одного человека. "
                  "В групповом режиме границы уточняются по составу участников."),
            wraplength=680,
        ).pack(anchor="w", fill="x", pady=(0, 10))
        portrait = ttk.LabelFrame(parent, text="Портреты", padding=8)
        portrait.pack(fill="x")
        self._build_series_advanced(portrait)

    def _build_series_advanced(self, tab):
        tab.columnconfigure(1, weight=1)
        row = 0
        row = self._combo_row(
            tab,
            row,
            "Метод разделения серий:",
            self.series_algorithm_var,
            ("dbscan", "sequential"),
            "dbscan — сопоставляет лица во всём временном блоке и затем разделяет его на последовательные серии. Обычно это наиболее устойчивый вариант. sequential — сравнивает соседние кадры по порядку съёмки и подтверждает смену человека несколькими кадрами.",
        )

        ttk.Label(tab, text="Серые поля относятся к другому методу или к отключённой проверке.", wraplength=790).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 10)); row += 1

        row = self._section(tab, row, "Метод разделения")
        ttk.Label(
            tab,
            text="Параметры ниже применяются к выбранному методу разделения серий.",
            wraplength=790,
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 6)); row += 1

        r = row
        row = self._spin_row(tab, row, "Sequential — порог сходства личности:", self.sequential_similarity_var, 0.20, 0.80, 0.01,
            "По умолчанию 0.42. Чем выше порог, тем больше сходства требуется для продолжения серии. Повышайте, если объединяются разные люди. Снижайте, если серия одного человека дробится.")
        self._sequential_only_widgets.extend(self._grid_row_widgets(tab, r))
        r = row
        row = self._spin_row(tab, row, "Sequential — кадров для подтверждения смены:", self.sequential_confirm_frames_var, 1, 6, 1,
            "По умолчанию 2. Чем больше кадров подряд нужно для подтверждения смены человека, тем меньше случайных разделений и тем легче пропустить короткую серию.")
        self._sequential_only_widgets.extend(self._grid_row_widgets(tab, r))

        row = self._section(tab, row, "Параметры только DBSCAN")
        for label, var, lo, hi, inc, help_text in [
            ("DBSCAN distance:", self.dbscan_distance_var, 0.10, 0.60, 0.01, "Рекомендуется: 0.25–0.30; по умолчанию 0.27. Меньше → строже разделяет похожих детей, но может дробить одного."),
            ("DBSCAN минимум кадров:", self.dbscan_min_samples_var, 1, 5, 1, "По умолчанию 2. Столько похожих наблюдений, включая сам кадр, нужно для формирования плотной группы. При 1 возможны одиночные группы. Повышение уменьшает число случайных совпадений."),
            ("DBSCAN — объединение соседних фрагментов:", self.segment_merge_distance_var, 0.20, 0.50, 0.01, "По умолчанию 0.32. Более мягкий второй порог для соседних фрагментов одного ребёнка."),
            ("DBSCAN — мин. уверенных кадров серии:", self.min_confirmed_frames_var, 1, 6, 1, "По умолчанию 2. Столько кадров должны пройти проверку уверенности и площади лица. Повышение отсекает случайные лица, но может исключить короткие серии."),
            ("DBSCAN — порог подтверждения лица:", self.confirm_det_thresh_var, 0.20, 0.90, 0.05, "По умолчанию 0.45. Минимальная уверенность детектора, при которой лицо подтверждает серию. Повышайте при ложных срабатываниях, снижайте при частых пропусках лиц."),
            ("DBSCAN — мин. площадь подтверждающего лица, %:", self.confirm_face_min_pct_var, 0.01, 2.0, 0.01, "По умолчанию 0.05% площади кадра. Более мелкие лица не подтверждают серию. Повышайте, если мешают люди на заднем плане."),
        ]:
            r = row
            row = self._spin_row(tab, row, label, var, lo, hi, inc, help_text)
            self._dbscan_only_widgets.extend(self._grid_row_widgets(tab, r))

        row = self._section(tab, row, "Страховка от редкого пропуска ребёнка")
        row = self._check_row(tab, row, "Проверять пропущенные границы вторым методом:", self.portrait_boundary_guard_var,
            "Быстрый этап без повторного InsightFace. Если выбран DBSCAN, sequential предлагает только подозрительные границы; если выбран sequential — предложения делает DBSCAN. Граница принимается лишь после независимой локальной проверки embeddings.")
        for label, var, lo, hi, inc, help_text in [
            ("Страховка — окно кадров с каждой стороны:", self.portrait_boundary_guard_window_var, 2, 8, 1, "По умолчанию 4. Для каждой предложенной границы сравниваются ближайшие пригодные embeddings слева и справа."),
            ("Страховка — мин. embeddings с каждой стороны:", self.portrait_boundary_guard_min_evidence_var, 2, 6, 1, "По умолчанию 2. Не позволяет одному случайному плохому embedding создать нового ребёнка."),
            ("Страховка — мин. дистанция локальных identity:", self.portrait_boundary_guard_distance_var, 0.05, 0.50, 0.01, "По умолчанию 0.16. Меньше → чувствительнее к похожим детям, но выше риск лишнего разделения."),
            ("Страховка — мин. преимущество своей стороны:", self.portrait_boundary_guard_margin_var, 0.02, 0.40, 0.01, "По умолчанию 0.10. Каждый блок должен заметно лучше совпадать со своим локальным центроидом, чем с соседним."),
        ]:
            r = row
            row = self._spin_row(tab, row, label, var, lo, hi, inc, help_text)
            self._portrait_boundary_guard_option_widgets.extend(self._grid_row_widgets(tab, r))

        row = self._section(tab, row, "Повторные позы одного ребёнка")
        ttk.Label(
            tab,
            text="Режим «Один ребёнок / разные позы» включается на основном экране. Ниже — только его дополнительные пороги.",
            wraplength=790,
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 6)); row += 1
        for label, var, lo, hi, inc, help_text in [
            ("Повторные позы — искать среди ближайших серий:", self.repeat_pose_max_series_gap_var, 1, 10, 1, "По умолчанию 3. Поиск локальный: 3 означает текущая серия может совпасть с тем же ребёнком максимум через две промежуточные серии."),
            ("Повторные позы — макс. пауза, сек:", self.repeat_pose_max_seconds_var, 0.0, 900.0, 10.0, "По умолчанию 180 секунд. 0 отключает ограничение по времени, но это менее безопасно."),
            ("Повторные позы — мин. embeddings серии:", self.repeat_pose_min_evidence_var, 2, 6, 1, "По умолчанию 2. Серия с одним usable embedding не связывается автоматически с другой."),
            ("Повторные позы — макс. дистанция identity:", self.repeat_pose_distance_var, 0.08, 0.45, 0.01, "По умолчанию 0.24. Меньше → безопаснее, но сложный профиль того же ребёнка может не связаться."),
            ("Повторные позы — мин. медианное сходство:", self.repeat_pose_pair_similarity_var, 0.40, 0.95, 0.01, "По умолчанию 0.68. Несколько embeddings двух серий должны устойчиво совпадать, а не только одна пара кадров."),
            ("Повторные позы — доля совпавших пар:", self.repeat_pose_vote_fraction_var, 0.50, 1.00, 0.05, "По умолчанию 0.65. Защита от случайного высокого совпадения одной пары."),
            ("Повторные позы — мин. связность серии:", self.repeat_pose_cohesion_var, 0.50, 1.00, 0.01, "По умолчанию 0.78. Каждая серия должна сама выглядеть как устойчивая identity."),
            ("Повторные позы — запас до второго кандидата:", self.repeat_pose_margin_var, 0.00, 0.20, 0.005, "По умолчанию 0.035. Если два разных ребёнка почти одинаково похожи, совпадение считается неоднозначным и не объединяется."),
            ("Позы — максимум YELLOW на ребёнка:", self.repeat_pose_max_yellows_var, 0, 5, 1, "По умолчанию 3. RED всегда один; каждая YELLOW должна представлять отдельную явно отличающуюся позу."),
            ("Позы — мин. кадров в отдельной позе:", self.repeat_pose_min_pose_frames_var, 1, 6, 1, "По умолчанию 2. Одиночный случайный поворот головы не создаёт YELLOW; отдельная поза должна повториться хотя бы на двух кадрах."),
            ("Позы — мин. уверенность поворота головы:", self.repeat_pose_min_head_conf_var, 0.10, 0.90, 0.05, "По умолчанию 0.30. Слабая оценка head pose не может сама создать новую позу."),
            ("Позы — мин. разница yaw, градусов:", self.repeat_pose_yaw_delta_var, 8.0, 45.0, 1.0, "По умолчанию 20°. Такой поворот головы уже сам по себе считается заметно другой позой."),
            ("Позы — мин. разница pitch, градусов:", self.repeat_pose_pitch_delta_var, 8.0, 40.0, 1.0, "По умолчанию 16°. Небольшой наклон головы отдельной позой не считается."),
            ("Позы — мин. сдвиг лица в кадре:", self.repeat_pose_center_shift_var, 0.03, 0.30, 0.01, "По умолчанию 0.11 ширины/высоты кадра. Сам по себе сдвиг недостаточен: нужен ещё второй сильный признак."),
            ("Позы — мин. изменение масштаба лица:", self.repeat_pose_scale_change_var, 0.10, 1.00, 0.05, "По умолчанию 0.32 (32%). Само кадрирование не создаёт YELLOW без дополнительного отличия."),
        ]:
            r = row
            row = self._spin_row(tab, row, label, var, lo, hi, inc, help_text)
            self._portrait_repeat_option_widgets.extend(self._grid_row_widgets(tab, r))

        row = self._section(tab, row, "Общие для обоих методов")
        row = self._spin_row(tab, row, "Допуск кадров без embedding:", self.no_face_tolerance_var, 0, 8, 1,
            "Сколько кадров без признаков лица допускается внутри серии. Рекомендуется: 2–4; по умолчанию 3.")
        row = self._spin_row(tab, row, "Макс. пауза внутри блока, сек:", self.gap_var, 0.3, 60.0, 0.5,
            "Граница предварительного временного блока. По умолчанию 12 с.")
        row = self._spin_row(tab, row, "Макс. пропуск номера файла:", self.name_gap_var, 1, 30, 1,
            "По умолчанию 5. Это максимальная разница номеров соседних кадров. Например, 100 и 105 попадут в один блок, если позволяет время. Увеличьте, если часть снимков удалена.")
        row = self._spin_row(tab, row, "Объединение через паузу, сек:", self.cross_merge_seconds_var, 0.0, 180.0, 5.0,
            "По умолчанию 45 секунд. Увеличьте, если снимаете одного человека с перерывами. При 0 объединение возможно только при нулевой паузе.")
        row = self._spin_row(tab, row, "Дистанция объединения через паузу:", self.cross_merge_distance_var, 0.15, 0.45, 0.01,
            "Максимальная дистанция между признаками лиц при объединении соседних серий; по умолчанию 0.30.")
        row = self._spin_row(tab, row, "Мин. кадров итоговой серии:", self.min_frames_var, 1, 20, 1,
            "Минимальное число кадров в серии. Рекомендуется 2; для одиночных портретов можно поставить 1.")
        ttk.Button(tab, text="Восстановить базовые параметры серий", command=lambda: self._apply_series_profile("Сбалансированный")).grid(row=row, column=0, columnspan=2, sticky="w", pady=(10, 0))

    def _build_portrait_detector_advanced(self, tab):
        tab.columnconfigure(1, weight=1)
        row = 0
        row = self._spin_row(tab, row, "preview, длинная сторона:", self.preview_var, 1024, 5000, 128,
            "По умолчанию 2048 пикселей по длинной стороне. Больший размер сохраняет больше мелких деталей, но требует больше времени и памяти. Обычно достаточно 1800–2400.")
        row = self._spin_row(tab, row, "порог детектора:", self.det_thresh_var, 0.10, 0.80, 0.05,
            "По умолчанию 0.25. Уменьшите порог, если детектор пропускает лица. Повышайте, если за лица часто принимаются посторонние объекты. Обычно подходит 0.20–0.30.")
        row = self._spin_row(tab, row, "размер детектора, px:", self.det_size_portrait_var, 320, 1280, 32,
            "По умолчанию 640 пикселей. Для дальних и ростовых портретов попробуйте 800–1024. При увеличении детектор видит более мелкие лица и работает дольше. Значение должно делиться на 32.")
        row = self._spin_row(tab, row, "мин. площадь лица, %:", self.face_min_pct_var, 0.01, 5.0, 0.01,
            "По умолчанию 0.05% площади кадра. Лица меньшего размера пропускаются. Снижайте для ростовых портретов, повышайте, чтобы исключить людей на заднем плане.")

    def _build_group_advanced(self, tab):
        tab.columnconfigure(1, weight=1)
        row = 0
        row = self._section(tab, row, "Основной проход")
        row = self._spin_row(tab, row, "preview, длинная сторона:", self.group_preview_var, 1600, 6000, 128,
            "По умолчанию 3200 пикселей по длинной стороне. Увеличение помогает сохранить детали дальних лиц, но требует больше памяти и времени. Для финальной проверки взгляда размер задаётся отдельно.")
        row = self._spin_row(tab, row, "размер детектора, px:", self.group_det_size_var, 512, 2048, 32,
            "По умолчанию 1024 пикселя. Увеличьте, если в заднем ряду пропускаются мелкие лица. Больший размер увеличивает время обработки. Значение должно делиться на 32.")
        row = self._spin_row(tab, row, "порог детектора:", self.group_det_thresh_var, 0.08, 0.60, 0.01,
            "По умолчанию 0.22. Уменьшите порог, если пропускаются участники группы. Повышайте, если за лица часто принимаются посторонние объекты.")
        row = self._spin_row(tab, row, "мин. площадь лица, %:", self.group_min_face_pct_var, 0.005, 1.0, 0.005,
            "По умолчанию 0.035% площади кадра. Лица меньшего размера пропускаются. Снижайте для дальних рядов, повышайте для исключения людей на заднем плане.")
        row = self._section(tab, row, "Взгляд в камеру — финальная проверка")
        ttk.Label(
            tab,
            text="Параметры финальной проверки взгляда среди лучших дублей. Проверка включается в параметрах задания.",
            wraplength=790,
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 6)); row += 1
        for label, var, lo, hi, inc, help_text in [
            ("Взгляд — сколько лучших дублей проверять:", self.group_camera_attention_shortlist_var, 2, 8, 1, "По умолчанию 5. Задаёт число лучших кадров для первой проверки. Если уверенных оценок недостаточно, программа может проверить дополнительные кадры. Увеличение числа кандидатов обычно замедляет обработку."),
            ("Взгляд — preview, длинная сторона:", self.group_camera_attention_preview_var, 2400, 7000, 128, "По умолчанию 4800. Это применяется только к короткому списку лучших кадров, а не ко всей съёмке."),
            ("Взгляд — размер детектора, px:", self.group_camera_attention_det_size_var, 640, 2048, 32, "По умолчанию 1280. Кратно 32. Этот детектор используется только для короткого списка финальной проверки взгляда."),
            ("Взгляд — мин. ширина глаза, px:", self.group_camera_attention_min_eye_px_var, 8.0, 40.0, 1.0, "По умолчанию 14 px. Меньше → больше детей получают оценку взгляда, но растёт риск ошибки. Для глаз меньше порога взгляд считается неопределённым."),
        ]:
            r = row
            row = self._spin_row(tab, row, label, var, lo, hi, inc, help_text)
            row_widgets = self._grid_row_widgets(tab, r)
            self._camera_attention_option_widgets.extend(row_widgets)
            if label.startswith("Взгляд — размер детектора"):
                self._camera_attention_detector_widgets.extend(row_widgets)

    @staticmethod
    def _cache_files():
        folder = ROOT / "runtime" / "cache"
        db = "frame_assessments.sqlite3"
        return [folder / name for name in (db, db+"-wal", db+"-shm", db+"-journal", "capture_times.json")]

    def _refresh_cache(self):
        total = 0
        found = False
        try:
            for path in self._cache_files():
                try:
                    total += path.stat().st_size
                    found = True
                except FileNotFoundError:
                    continue
        except OSError:
            self.cache_info.set("Кэш недоступен")
            self.clear_cache_btn.configure(state="disabled")
            return
        size = f"{total/1048576:.1f} МБ" if total >= 1048576 else f"{(total+1023)//1024} КБ"
        self.cache_info.set("Кэш анализа  ·  " + size)
        self.clear_cache_btn.configure(state="normal" if found and self._started_at is None else "disabled")

    def _clear_cache(self):
        if self._started_at is not None or self.worker is not None:
            return
        if not messagebox.askyesno("Очистить кэш?", "Удалить результаты анализа лиц и кэш EXIF для всех папок?\n\nФотографии, метки, модели и настройки сохранятся.", parent=self):
            return
        try:
            for path in self._cache_files():
                path.unlink(missing_ok=True)
        except OSError as exc:
            messagebox.showerror("Очистка кэша", f"Не удалось полностью очистить кэш. Закройте другие окна Photo Select AI и повторите попытку.\n{exc}", parent=self)
        finally:
            self._refresh_cache()

    def _update_timing(self, now=None):
        if self._started_at is None:
            return
        elapsed = max(0, (monotonic() if now is None else now) - self._started_at)
        hours, rest = divmod(int(elapsed), 3600)
        minutes, seconds = divmod(rest, 60)
        rate = f"{self._processed/elapsed:.2f}".replace(".", ",") if elapsed and self._processed else "—"
        analysis = f"{self._analysis_rate:.2f}".replace(".", ",") if self._analysis_rate else "—"
        self.timing_var.set(f"Время  {hours:02}:{minutes:02}:{seconds:02}     •     За всё время  {rate} кадр/с     •     Основной анализ  {analysis} кадр/с")

    def _build_runtime_advanced(self, tab):
        tab.columnconfigure(1, weight=1)
        row = 0
        ttk.Label(tab, text="Настройки модели оценки лиц, производительности и InsightFace/CUDA.", wraplength=790).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 10)); row += 1

        ttk.Label(tab, textvariable=self.cache_info).grid(row=row, column=0, sticky="w")
        self.clear_cache_btn = ttk.Button(tab, text="Очистить кэш", command=self._clear_cache)
        self.clear_cache_btn.grid(row=row, column=1, sticky="w", pady=(0, 6))
        ToolTip(self.clear_cache_btn, "Удаляет сохранённые результаты анализа лиц и время съёмки из EXIF для всех папок. Следующий анализ займёт больше времени. Модели, настройки, фотографии и метки сохранятся.")
        self._refresh_cache()
        row += 1
        row = self._combo_row(tab, row, "Лимит кэша:", self.cache_limit_var, tuple(CACHE_LIMITS),
            "Общий размер кэша анализа лиц и EXIF для всех папок. После задания при превышении лимита удаляются старые записи с запасом для новых. Во время работы размер может временно превысить лимит. Без ограничения — только ручная очистка. По умолчанию 1 ГБ.")
        row = self._section(tab, row, "Модель оценки лиц")
        available_models = _available_preference_model_labels(self.personal_preference_available)
        row = self._combo_row(
            tab, row, "Использовать модель:", self.portrait_preference_model_var,
            available_models,
            "Публичная FBP — стандартная модель. Моя модель — personal_preference.onnx из models/personal_preference. Публичная FBP + моя модель — обе оценки имеют равный вес.",
        )
        model_status = (
            "Личная модель найдена: personal_preference.onnx. Доступны все три режима."
            if self.personal_preference_available
            else "Личная модель не найдена. Доступна только публичная FBP. Чтобы включить персональные режимы, скопируйте personal_preference.onnx из Group Face Picker в models/personal_preference и перезапустите Photo Select AI."
        )
        ttk.Label(tab, text=model_status, wraplength=790).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(0, 10)
        ); row += 1

        row = self._section(tab, row, "Производительность")
        row = self._spin_row(tab, row, "Параллельные задачи EXIF и preview:", self.cpu_workers_var, 1, 8, 1,
            "Рекомендуется: 2. Это число используется для selective EXIF-чтения и предзагрузки изображений. Финальная XMP-запись выполняется отдельно и последовательно внутри каждого логического ресурса RAW+JPEG. На SSD можно попробовать 3–4; для HDD слишком большое значение может не ускорить работу.")
        row = self._section(tab, row, "Экспериментальное ускорение GPU")
        r = row
        row = self._check_row(tab, row, "Параллельный InsightFace-анализ:", self.parallel_face_analysis_var,
            "По умолчанию выключено. Создаёт несколько независимых InsightFace/ONNX Runtime сессий и анализирует разные кадры одновременно. Это увеличивает расход VRAM. Для 32 ГБ VRAM разумно начать с 2 сессий.")
        self._gpu_control_widgets.extend(self._grid_row_widgets(tab, r))
        r = row
        row = self._spin_row(tab, row, "Параллельных GPU-сеансов InsightFace:", self.parallel_face_workers_var, 2, 4, 1,
            "Действует только при включённом параллельном анализе. Начните с 2. 3–4 могут дать прирост только если одна сессия не загружает GPU полностью; расход VRAM растёт примерно вместе с числом сессий.")
        self._parallel_face_option_widgets.extend(self._grid_row_widgets(tab, r))
        ttk.Label(tab, text="Результаты параллельного анализа собираются обратно в исходном порядке кадров. Если дополнительная CUDA-сессия не создастся, программа продолжит с меньшим числом сессий.", wraplength=790).grid(row=row, column=0, columnspan=3, sticky="w", pady=(6, 10)); row += 1

        row = self._section(tab, row, "Защита видеопамяти")
        r = row
        row = self._check_row(
            tab, row, "Безопасное управление VRAM:", self.gpu_memory_safe_mode_var,
            "Рекомендуется: включено. Ограничивает рост CUDA memory arena, задаёт лимит на одну ORT-сессию, а для финальной Group-проверки взгляда использует отдельный лимит числа GPU-сессий."
        )
        self._gpu_control_widgets.extend(self._grid_row_widgets(tab, r))
        r = row
        row = self._spin_row(
            tab, row, "Бюджет CUDA arena на 1 InsightFace-worker, ГБ:", self.gpu_session_mem_limit_gb_var, 3.0, 16.0, 0.5,
            "Рекомендуется: 6 ГБ. InsightFace-worker содержит 3 ORT-модели (детектор, recognition, landmarks), поэтому этот бюджет делится между тремя CUDA arena. Это не предварительное резервирование и не абсолютный лимит всего процесса, но он не даёт отдельной ORT arena разрастись до всей VRAM."
        )
        self._gpu_memory_safe_option_widgets.extend(self._grid_row_widgets(tab, r))
        r = row
        row = self._spin_row(
            tab, row, "Макс. GPU-сессий для Group-проверки взгляда:", self.group_secondary_face_workers_var, 1, 4, 1,
            "Рекомендуется: 2. Ограничивает число GPU-сессий только при финальной проверке взгляда. Меньшее число сессий снижает расход видеопамяти; основной анализ использует отдельную настройку параллельных сеансов."
        )
        secondary_widgets = self._grid_row_widgets(tab, r)
        self._gpu_memory_safe_option_widgets.extend(secondary_widgets)
        self._gpu_secondary_worker_widgets.extend(secondary_widgets)
        r = row
        row = self._spin_row(
            tab, row, "Перезапуск gaze-сессий каждые N групп:", self.group_gpu_recycle_every_var, 0, 50, 1,
            "Рекомендуется: 8. Периодически уничтожает и создаёт заново только отдельный пул проверки взгляда, чтобы CUDA/ORT-кэш не накапливался всю съёмку. 0 отключает периодический перезапуск."
        )
        self._gpu_memory_safe_option_widgets.extend(self._grid_row_widgets(tab, r))
        ttk.Label(
            tab,
            text="Лимит числа сессий для проверки взгляда не изменяет число параллельных сеансов основного анализа. Ограничение памяти одной сессии действует отдельно.",
            wraplength=790,
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(6, 10)); row += 1

        r = row
        row = self._combo_row(tab, row, "Устройство InsightFace:", self.provider_var, ("auto", "cuda", "cpu"),
            "auto — CUDA при наличии совместимой NVIDIA и GPU-версии ONNX Runtime, иначе CPU. cpu — только процессор. cuda — использовать NVIDIA.")
        self._provider_combo = next(w for w in self._grid_row_widgets(tab, r) if isinstance(w, ttk.Combobox))
        r = row
        row = self._combo_row(tab, row, "Алгоритм cuDNN Conv:", self.cuda_algo_var, ("HEURISTIC", "EXHAUSTIVE", "DEFAULT"),
            "HEURISTIC быстро подбирает алгоритм свёртки и используется по умолчанию. EXHAUSTIVE сравнивает варианты при запуске, что может увеличить время подготовки. DEFAULT использует стандартный алгоритм. Действует при работе через CUDA.")
        self._gpu_control_widgets.extend(self._grid_row_widgets(tab, r))
        r = row
        row = self._check_row(tab, row, "Автопереход CUDA → CPU при ошибке:", self.cuda_fallback_var,
            "При ошибке CUDA программа попробует продолжить анализ на процессоре. Это может увеличить время обработки. При отключённом переходе ошибка GPU может остановить анализ.")
        self._gpu_control_widgets.extend(self._grid_row_widgets(tab, r))
        self._gpu_status_var = tk.StringVar(value="Определение доступности CUDA…")
        ttk.Label(tab, textvariable=self._gpu_status_var, wraplength=790).grid(row=row, column=0, columnspan=3, sticky="w", pady=(6, 0))

    def _section(self, parent, row: int, title: str) -> int:
        ttk.Label(parent, text=title, font=("TkDefaultFont", 10, "bold")).grid(row=row, column=0, columnspan=3, sticky="w", pady=(10 if row else 0, 3))
        return row + 1

    def _help_label(self, parent, row: int, text: str, help_text: str):
        caption = ttk.Label(parent, text=text)
        caption.grid(row=row, column=0, sticky="w", pady=3)
        ToolTip(caption, help_text)
        help_label = ttk.Label(parent, text=" ⓘ ", anchor="center", cursor="hand2")
        help_label.grid(row=row, column=2, sticky="w", padx=(6, 0))
        ToolTip(help_label, help_text)

    @staticmethod
    def _fmt_bound(value: float) -> str:
        if float(value).is_integer():
            return str(int(value))
        return f"{value:g}"

    def _spin_row(self, parent, row, label, var, from_, to, increment, help_text):
        range_help = (
            f"Минимум: {self._fmt_bound(float(from_))}\n"
            f"Максимум: {self._fmt_bound(float(to))}\n\n"
            f"{help_text}"
        )
        self._help_label(parent, row, label, range_help)
        widget = ttk.Spinbox(parent, from_=from_, to=to, increment=increment, textvariable=var, width=14)
        widget.grid(row=row, column=1, sticky="w", padx=(8, 0), pady=3)
        ToolTip(widget, range_help)
        self._numeric_specs.append((var, label.rstrip(":"), float(from_), float(to)))
        return row + 1

    def _combo_row(self, parent, row, label, var, values, help_text, command=None):
        self._help_label(parent, row, label, help_text)
        widget = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=30)
        widget.grid(row=row, column=1, sticky="w", padx=(8, 0), pady=3)
        ToolTip(widget, help_text)
        if command:
            widget.bind("<<ComboboxSelected>>", lambda _e: command())
        return row + 1

    def _entry_row(self, parent, row, label, var, help_text):
        self._help_label(parent, row, label, help_text)
        widget = ttk.Entry(parent, textvariable=var, width=30)
        widget.grid(row=row, column=1, sticky="w", padx=(8, 0), pady=3)
        ToolTip(widget, help_text)
        return row + 1

    def _check_row(self, parent, row, label, var, help_text):
        self._help_label(parent, row, label, help_text)
        widget = ttk.Checkbutton(parent, variable=var)
        widget.grid(row=row, column=1, sticky="w", padx=(8, 0), pady=3)
        ToolTip(widget, help_text)
        return row + 1

    @staticmethod
    def _grid_row_widgets(parent, row: int) -> list[tk.Widget]:
        return list(parent.grid_slaves(row=row))

    @staticmethod
    def _set_widgets_enabled(widgets, enabled: bool) -> None:
        for widget in widgets:
            try:
                if isinstance(widget, ttk.Widget):
                    widget.state(["!disabled"] if enabled else ["disabled"])
                else:
                    widget.configure(state="normal" if enabled else "disabled")
            except (tk.TclError, AttributeError):
                pass

    def _repeat_pose_mode_code(self) -> str:
        value = str(self.repeat_pose_mode_var.get())
        return PORTRAIT_REPEAT_MODES.get(value, value.lower())

    def _portrait_preference_model_code(self) -> str:
        value = str(self.portrait_preference_model_var.get())
        if value in PREFERENCE_MODEL_MODES:
            code = PREFERENCE_MODEL_MODES[value]
        else:
            value = value.strip().lower()
            code = value if value in PREFERENCE_MODEL_CODES else "public"
        if code in {"personal", "combined"} and not self.personal_preference_available:
            return "public"
        return code

    def _update_label_widgets(self):
        scheme = self.scheme_var.get().strip().lower()
        custom = scheme == "custom"
        config = {"xmp": { **self.base_config["xmp"], "scheme": scheme}}
        for role, widgets, custom_var, resolver in (
            ("red", self._custom_red_widgets, self.custom_red_var, red_label_value),
            ("yellow", self._custom_yellow_widgets, self.custom_yellow_var, yellow_label_value),
            ("reject", self._custom_reject_widgets, self.reject_label_var, reject_label_value),
        ):
            display_var = custom_var if custom else self._preset_label_vars[role]
            if not custom:
                display_var.set(resolver(config))
            for widget in widgets:
                if isinstance(widget, ttk.Entry):
                    widget.configure(textvariable=display_var)
            self._set_widgets_enabled(widgets, custom)

    def _apply_context_states(self):
        if not hasattr(self, "pages"):
            return
        algorithm = self.series_algorithm_var.get().strip().lower()
        repeat_enabled = self._repeat_pose_mode_code() == "best_red_pose_yellow"
        self._set_widgets_enabled(self._dbscan_only_widgets, algorithm == "dbscan")
        self._set_widgets_enabled(self._sequential_only_widgets, algorithm == "sequential")
        self._set_widgets_enabled(self._portrait_boundary_guard_option_widgets, bool(self.portrait_boundary_guard_var.get()))
        self._set_widgets_enabled(self._portrait_repeat_option_widgets, repeat_enabled)
        self._set_widgets_enabled(self._portrait_repeat_basic_option_widgets, repeat_enabled)
        camera_enabled = bool(self.group_camera_attention_var.get())
        self._set_widgets_enabled(self._camera_attention_option_widgets, camera_enabled)
        self._set_widgets_enabled(self._camera_attention_detector_widgets, camera_enabled)
        self._set_widgets_enabled(self._yellow_option_widgets, bool(self.group_find_candidates_var.get()))
        self._update_label_widgets()
        if hasattr(self, "_provider_combo"):
            self._provider_combo.configure(values=("auto", "cuda", "cpu") if self._cuda_candidate is not False else ("auto", "cpu"))
            if self._cuda_candidate is False and self.provider_var.get() == "cuda":
                self.provider_var.set("auto")
            self._gpu_status_var.set(
                "CUDA доступна для проверки при запуске анализа." if self._cuda_candidate and self.provider_var.get() != "cpu"
                else "Выбран CPU. Настройки GPU не используются." if self.provider_var.get() == "cpu"
                else "CUDA недоступна: используется CPU." if self._cuda_candidate is False
                else "Определение доступности CUDA…")
        gpu_enabled = self._gpu_controls_active()
        self._set_widgets_enabled(self._gpu_control_widgets, gpu_enabled)
        parallel_enabled = gpu_enabled and bool(self.parallel_face_analysis_var.get())
        self._set_widgets_enabled(self._parallel_face_option_widgets, parallel_enabled)
        safe_vram = gpu_enabled and bool(self.gpu_memory_safe_mode_var.get())
        self._set_widgets_enabled(self._gpu_memory_safe_option_widgets, safe_vram)
        self._set_widgets_enabled(self._gpu_secondary_worker_widgets, safe_vram and parallel_enabled)

    def _install_profile_traces(self):
        series_vars = (
            self.series_algorithm_var, self.sequential_similarity_var, self.sequential_confirm_frames_var,
            self.dbscan_distance_var, self.dbscan_min_samples_var,
            self.segment_merge_distance_var, self.min_confirmed_frames_var,
            self.confirm_det_thresh_var, self.confirm_face_min_pct_var, self.no_face_tolerance_var,
            self.gap_var, self.name_gap_var, self.cross_merge_seconds_var, self.cross_merge_distance_var,
            self.min_frames_var, self.det_thresh_var, self.det_size_portrait_var, self.face_min_pct_var,
        )
        for var in series_vars:
            var.trace_add("write", lambda *_: self._series_changed())

    def _series_changed(self):
        if self._applying_profile:
            return
        try:
            self.series_profile_var.set(self._infer_series_profile())
        except (tk.TclError, ValueError, TypeError):
            self.series_profile_var.set(SERIES_CUSTOM)
        self._update_profile_descriptions()

    def _infer_series_profile(self) -> str:
        current = {
            "dbscan_distance": float(self.dbscan_distance_var.get()),
            "dbscan_min_samples": int(self.dbscan_min_samples_var.get()),
            "segment_merge_distance": float(self.segment_merge_distance_var.get()),
            "min_confirmed_frames": int(self.min_confirmed_frames_var.get()),
            "confirm_det_thresh": float(self.confirm_det_thresh_var.get()),
            "confirm_face_min_pct": float(self.confirm_face_min_pct_var.get()),
            "no_face_tolerance": int(self.no_face_tolerance_var.get()),
            "gap": float(self.gap_var.get()),
            "name_gap": int(self.name_gap_var.get()),
            "cross_merge_seconds": float(self.cross_merge_seconds_var.get()),
            "cross_merge_distance": float(self.cross_merge_distance_var.get()),
            "min_frames": int(self.min_frames_var.get()),
            "det_thresh": float(self.det_thresh_var.get()),
            "det_size": int(self.det_size_portrait_var.get()),
            "face_min_pct": float(self.face_min_pct_var.get()),
        }
        for name, profile in SERIES_PROFILES.items():
            if _mapping_close(current, profile):
                return name
        return SERIES_CUSTOM

    def _on_series_profile_selected(self):
        name = self.series_profile_var.get()
        if name != SERIES_CUSTOM:
            self._apply_series_profile(name)
        self._update_profile_descriptions()

    def _apply_series_profile(self, name: str):
        profile = SERIES_PROFILES[name]
        self._applying_profile = True
        try:
            self.dbscan_distance_var.set(profile["dbscan_distance"])
            self.dbscan_min_samples_var.set(profile["dbscan_min_samples"])
            self.segment_merge_distance_var.set(profile["segment_merge_distance"])
            self.min_confirmed_frames_var.set(profile["min_confirmed_frames"])
            self.confirm_det_thresh_var.set(profile["confirm_det_thresh"])
            self.confirm_face_min_pct_var.set(profile["confirm_face_min_pct"])
            self.no_face_tolerance_var.set(profile["no_face_tolerance"])
            self.gap_var.set(profile["gap"])
            self.name_gap_var.set(profile["name_gap"])
            self.cross_merge_seconds_var.set(profile["cross_merge_seconds"])
            self.cross_merge_distance_var.set(profile["cross_merge_distance"])
            self.min_frames_var.set(profile["min_frames"])
            self.det_thresh_var.set(profile["det_thresh"])
            self.det_size_portrait_var.set(profile["det_size"])
            self.face_min_pct_var.set(profile["face_min_pct"])
            self.series_profile_var.set(name)
        finally:
            self._applying_profile = False
        self._update_profile_descriptions()

    def _update_profile_descriptions(self):
        series_text = {
            "Сбалансированный": "Рекомендуемые базовые параметры для обычных серий 3–20 кадров. Метод DBSCAN/sequential выбирается отдельно.",
            "Меньше повторов": "Чуть активнее объединяет соседние фрагменты/серии одного ребёнка. DBSCAN-специфичные части профиля при sequential автоматически не участвуют.",
            "Строже к случайным кадрам": "Усиливает DBSCAN-проверку подтверждений. При sequential DBSCAN-специфичные значения видны, но заблокированы и не влияют на результат.",
            "Чувствительнее к сложным лицам": "Повышает чувствительность детектора и увеличивает размер входного изображения для обнаружения сложных лиц.",
            SERIES_CUSTOM: "Параметры серии заданы вручную. Метод разделения выбирается отдельно.",
        }
        self.series_profile_desc_var.set(series_text.get(self.series_profile_var.get(), ""))

    def _browse(self):
        folder = filedialog.askdirectory(initialdir=self.folder_var.get() or None)
        if folder:
            self.folder_var.set(folder)

    def _schedule_folder_validation(self):
        if self._folder_check_after:
            try:
                self.after_cancel(self._folder_check_after)
            except tk.TclError:
                pass
        self._folder_check_after = self.after(220, self._start_folder_validation)

    def _start_folder_validation(self):
        self._folder_check_after = None
        self._folder_check_token += 1
        token = self._folder_check_token
        raw = self.folder_var.get().strip().strip('"')
        self._folder_is_valid = False
        self._folder_photo_count = 0
        self._apply_start_state()
        if not raw:
            self.folder_status_var.set("Выберите папку съёмки")
            return
        folder = Path(raw)
        if not folder.is_dir():
            self.folder_status_var.set("Папка не существует")
            return
        self.folder_status_var.set("Поиск фотографий...")

        def work():
            count = count_supported_photos(folder, self.base_config["scan"]["extensions"], bool(self.base_config["scan"].get("recursive", True)))
            self.events.put(("folder_validation", (token, count)))

        threading.Thread(target=work, daemon=True).start()

    def _gpu_controls_active(self) -> bool:
        return self._cuda_candidate is not False and self.provider_var.get() != "cpu"

    def _validate_settings(self) -> bool:
        if not self.choose_var.get() and not self.reject_var.get():
            messagebox.showwarning("Photo Select AI", "Выберите хотя бы одно действие.")
            return False
        inactive_vars = {id(self.reject_option_vars[key]) for key in self._reject_inactive_keys()}
        if not self._gpu_controls_active() or not self.parallel_face_analysis_var.get():
            inactive_vars.add(id(self.parallel_face_workers_var))
        if not self._gpu_controls_active() or not self.gpu_memory_safe_mode_var.get():
            inactive_vars.update(id(v) for v in (
                self.gpu_session_mem_limit_gb_var, self.group_secondary_face_workers_var,
                self.group_gpu_recycle_every_var,
            ))
        elif not self.parallel_face_analysis_var.get():
            inactive_vars.add(id(self.group_secondary_face_workers_var))
        if self.mode_var.get() == "group":
            inactive_vars.update(id(v) for v in (
                self.preview_var, self.det_thresh_var, self.det_size_portrait_var, self.face_min_pct_var,
                self.gap_var, self.name_gap_var, self.min_frames_var, self.sequential_similarity_var,
                self.sequential_confirm_frames_var, self.dbscan_distance_var, self.dbscan_min_samples_var,
                self.segment_merge_distance_var, self.min_confirmed_frames_var, self.confirm_det_thresh_var,
                self.confirm_face_min_pct_var, self.cross_merge_seconds_var, self.cross_merge_distance_var,
                self.no_face_tolerance_var, self.portrait_boundary_guard_window_var, self.portrait_boundary_guard_min_evidence_var,
                self.portrait_boundary_guard_distance_var, self.portrait_boundary_guard_margin_var,
                self.repeat_pose_max_series_gap_var, self.repeat_pose_max_seconds_var, self.repeat_pose_min_evidence_var,
                self.repeat_pose_distance_var, self.repeat_pose_pair_similarity_var, self.repeat_pose_vote_fraction_var,
                self.repeat_pose_cohesion_var, self.repeat_pose_margin_var, self.repeat_pose_max_yellows_var, self.repeat_pose_min_pose_frames_var,
                self.repeat_pose_min_head_conf_var, self.repeat_pose_yaw_delta_var, self.repeat_pose_pitch_delta_var,
                self.repeat_pose_center_shift_var, self.repeat_pose_scale_change_var, self.eye_threshold_var,
            ))
            if not self.group_camera_attention_var.get():
                inactive_vars.update(id(v) for v in (self.group_camera_attention_shortlist_var, self.group_camera_attention_preview_var, self.group_camera_attention_det_size_var, self.group_camera_attention_min_eye_px_var))
        else:
            inactive_vars.update(id(v) for v in (self.group_head_turn_var, self.group_preview_var, self.group_det_size_var, self.group_det_thresh_var, self.group_min_face_pct_var, self.group_camera_attention_shortlist_var, self.group_camera_attention_preview_var, self.group_camera_attention_det_size_var, self.group_camera_attention_min_eye_px_var))
            if self.series_algorithm_var.get().strip().lower() == "dbscan":
                inactive_vars.update(id(v) for v in (self.sequential_similarity_var, self.sequential_confirm_frames_var))
            else:
                inactive_vars.update(id(v) for v in (self.dbscan_distance_var, self.dbscan_min_samples_var, self.segment_merge_distance_var, self.min_confirmed_frames_var, self.confirm_det_thresh_var, self.confirm_face_min_pct_var))
            if not self.portrait_boundary_guard_var.get():
                inactive_vars.update(id(v) for v in (self.portrait_boundary_guard_window_var, self.portrait_boundary_guard_min_evidence_var, self.portrait_boundary_guard_distance_var, self.portrait_boundary_guard_margin_var))
            if self._repeat_pose_mode_code() != "best_red_pose_yellow":
                inactive_vars.update(id(v) for v in (
                    self.repeat_pose_max_series_gap_var, self.repeat_pose_max_seconds_var, self.repeat_pose_min_evidence_var,
                    self.repeat_pose_distance_var, self.repeat_pose_pair_similarity_var, self.repeat_pose_vote_fraction_var,
                    self.repeat_pose_cohesion_var, self.repeat_pose_margin_var, self.repeat_pose_max_yellows_var, self.repeat_pose_min_pose_frames_var,
                    self.repeat_pose_min_head_conf_var, self.repeat_pose_yaw_delta_var, self.repeat_pose_pitch_delta_var,
                    self.repeat_pose_center_shift_var, self.repeat_pose_scale_change_var,
                ))

        if self.mode_var.get() != "group":
            inactive_vars.add(id(self.group_min_people_var))
        if self.mode_var.get() != "group" or not self.group_find_candidates_var.get():
            inactive_vars.update((id(self.group_min_extra_var), id(self.group_max_extra_var)))
        self._inactive_numbers = inactive_vars
        for var, label, minimum, maximum in self._numeric_specs:
            if id(var) in inactive_vars:
                continue
            try:
                value = float(var.get())
            except (tk.TclError, ValueError, TypeError):
                messagebox.showerror("Некорректная настройка", f"Параметр «{label}» должен быть числом.")
                return False
            if not minimum <= value <= maximum:
                messagebox.showerror(
                    "Некорректная настройка",
                    f"Параметр «{label}» вне допустимого диапазона.\n\nМинимум: {self._fmt_bound(minimum)}\nМаксимум: {self._fmt_bound(maximum)}\nТекущее значение: {value:g}",
                )
                return False
        if self.mode_var.get() == "portrait" and int(self.det_size_portrait_var.get()) % 32 != 0:
            messagebox.showerror("Некорректная настройка", "Портреты: размер детектора должен быть кратен 32.")
            return False
        if self.mode_var.get() == "group":
            if int(self.group_det_size_var.get()) % 32 != 0:
                messagebox.showerror("Некорректная настройка", "Группы: размер основного детектора должен быть кратен 32.")
                return False
            if self.group_camera_attention_var.get() and int(self.group_camera_attention_det_size_var.get()) % 32 != 0:
                messagebox.showerror("Некорректная настройка", "Группы: размер детектора проверки взгляда должен быть кратен 32.")
                return False
        try:
            if self.mode_var.get() == "group" and not 1600 <= int(self.group_preview_var.get()) <= 6000:
                raise ValueError("preview")
            if self.mode_var.get() == "group" and not 2 <= int(self.group_min_people_var.get()) <= 80:
                raise ValueError("min_people")
            if self.mode_var.get() == "group" and self.group_find_candidates_var.get() and not 0 <= int(self.group_max_extra_var.get()) <= 5:
                raise ValueError("max_extra")
            if self.mode_var.get() == "group" and self.group_find_candidates_var.get() and not 0 <= int(self.group_min_extra_var.get()) <= 5:
                raise ValueError("min_extra")
            if self.mode_var.get() == "group" and self.group_find_candidates_var.get() and int(self.group_min_extra_var.get()) > int(self.group_max_extra_var.get()):
                raise ValueError("extra_order")
        except Exception as exc:
            key = str(exc)
            if key == 'preview':
                msg = 'Group preview long edge должен быть в диапазоне 1600–6000.'
            elif key == 'min_people':
                msg = 'Мин. детей в группе должен быть в диапазоне 2–80.'
            elif key == 'max_extra':
                msg = 'YELLOW максимум должен быть в диапазоне 0–5.'
            elif key == 'min_extra':
                msg = 'YELLOW минимум должен быть в диапазоне 0–5.'
            else:
                msg = 'YELLOW минимум не может быть больше YELLOW максимум.'
            messagebox.showerror("Некорректная настройка", msg)
            return False
        yellow_is_used = self.mode_var.get() == "group" or (
            self.mode_var.get() == "portrait"
            and self._repeat_pose_mode_code() == "best_red_pose_yellow"
        )
        if yellow_is_used:
            scheme = self.scheme_var.get().strip().lower()
            if scheme == "custom":
                red = self.custom_red_var.get().strip() or "Select"
                yellow = self.custom_yellow_var.get().strip() or "Second"
                if red.casefold() == yellow.casefold():
                    messagebox.showerror(
                        "Цветовые метки",
                        "RED и YELLOW имеют одинаковое имя. Adobe хранит цветовую метку как одно значение xmp:Label, поэтому они будут выглядеть тем же цветом.\n\nУкажите разные точные названия красной и жёлтой меток Bridge/Lightroom.",
                    )
                    return False
        return True

    def _gpu_number(self, key, var, convert):
        # Disabled controls may contain a partially edited value. Keep the UI
        # state, but never let such a value prevent a CPU job from starting.
        try:
            return convert(var.get())
        except (tk.TclError, ValueError, TypeError):
            return convert(self.base_config["runtime"][key])

    def _label_policy_code(self) -> str:
        return next(key for key, label in LABEL_POLICIES.items() if label == self.label_policy_var.get())

    def _number(self, var):
        try:
            value = var.get()
        except (tk.TclError, ValueError, TypeError):
            if id(var) not in self._inactive_numbers or id(var) not in self._last_numbers:
                raise
            return self._last_numbers[id(var)]
        if id(var) not in self._inactive_numbers:
            self._last_numbers[id(var)] = value
        return value

    def _current_config(self) -> dict:
        # The group head-turn limit is independently configurable.
        group_rules = {
            "max_head_turn_deg": float(self._number(self.group_head_turn_var)),
            "min_people": int(self._number(self.group_min_people_var)),
            "find_headswap_candidates": bool(self.group_find_candidates_var.get()),
            "max_extra_candidates": int(self._number(self.group_max_extra_var)),
            "min_extra_candidates": int(self._number(self.group_min_extra_var)),
            "track_det_thresh": float(self._number(self.group_det_thresh_var)),
            "min_track_face_fraction": float(self._number(self.group_min_face_pct_var)) / 100.0,
            "camera_attention_enabled": bool(self.group_camera_attention_var.get()),
            "camera_attention_shortlist": int(self._number(self.group_camera_attention_shortlist_var)),
            "camera_attention_preview_long_edge": int(self._number(self.group_camera_attention_preview_var)),
            "camera_attention_det_size": int(self._number(self.group_camera_attention_det_size_var)),
            "camera_attention_min_eye_px": float(self._number(self.group_camera_attention_min_eye_px_var)),
        }
        return merged_config(
            self.base_config,
            {
                "series": {
                    "max_gap_seconds": float(self._number(self.gap_var)),
                    "max_filename_gap": int(self._number(self.name_gap_var)),
                    "min_frames": int(self._number(self.min_frames_var)),
                    "portrait_algorithm": self.series_algorithm_var.get(),
                    "portrait_same_person_similarity": float(self._number(self.sequential_similarity_var)),
                    "portrait_break_confirm_frames": int(self._number(self.sequential_confirm_frames_var)),
                    "portrait_dbscan_distance": float(self._number(self.dbscan_distance_var)),
                    "portrait_dbscan_min_samples": int(self._number(self.dbscan_min_samples_var)),
                    "portrait_segment_merge_distance": float(self._number(self.segment_merge_distance_var)),
                    "portrait_min_confirmed_frames": int(self._number(self.min_confirmed_frames_var)),
                    "portrait_confirm_det_thresh": float(self._number(self.confirm_det_thresh_var)),
                    "portrait_confirm_min_face_fraction": float(self._number(self.confirm_face_min_pct_var)) / 100.0,
                    "portrait_cross_block_merge_seconds": float(self._number(self.cross_merge_seconds_var)),
                    "portrait_cross_block_merge_distance": float(self._number(self.cross_merge_distance_var)),
                    "portrait_no_face_tolerance": int(self._number(self.no_face_tolerance_var)),
                    "portrait_boundary_guard_enabled": bool(self.portrait_boundary_guard_var.get()),
                    "portrait_boundary_guard_window": int(self._number(self.portrait_boundary_guard_window_var)),
                    "portrait_boundary_guard_min_evidence": int(self._number(self.portrait_boundary_guard_min_evidence_var)),
                    "portrait_boundary_guard_min_centroid_distance": float(self._number(self.portrait_boundary_guard_distance_var)),
                    "portrait_boundary_guard_min_identity_margin": float(self._number(self.portrait_boundary_guard_margin_var)),
                },
                "analysis": {
                    "insightface_provider": self.provider_var.get() if self._gpu_controls_active() else "cpu",
                    "insightface_cuda_conv_algo": self.cuda_algo_var.get(),
                    "insightface_cuda_fallback_cpu": bool(self.cuda_fallback_var.get()),
                    "insightface_det_thresh": float(self._number(self.det_thresh_var)),
                    "insightface_det_size_portrait": int(self._number(self.det_size_portrait_var)),
                    "face_min_fraction": float(self._number(self.face_min_pct_var)) / 100.0,
                    "insightface_det_size_group": int(self._number(self.group_det_size_var)),
                    "insightface_det_thresh_group": float(self._number(self.group_det_thresh_var)),
                    "eye_open_threshold": float(self._number(self.eye_threshold_var)),
                    "portrait_preference_model": self._portrait_preference_model_code(),
                },
                "portrait": {
                    "repeat_pose_mode": self._repeat_pose_mode_code(),
                    "repeat_pose_max_series_gap": int(self._number(self.repeat_pose_max_series_gap_var)),
                    "repeat_pose_max_seconds": float(self._number(self.repeat_pose_max_seconds_var)),
                    "repeat_pose_min_evidence": int(self._number(self.repeat_pose_min_evidence_var)),
                    "repeat_pose_profile_frames": max(5, int(self._number(self.repeat_pose_min_evidence_var))),
                    "repeat_pose_max_centroid_distance": float(self._number(self.repeat_pose_distance_var)),
                    "repeat_pose_min_pair_similarity": float(self._number(self.repeat_pose_pair_similarity_var)),
                    "repeat_pose_min_vote_fraction": float(self._number(self.repeat_pose_vote_fraction_var)),
                    "repeat_pose_min_cohesion": float(self._number(self.repeat_pose_cohesion_var)),
                    "repeat_pose_min_margin": float(self._number(self.repeat_pose_margin_var)),
                    "repeat_pose_max_yellows": int(self._number(self.repeat_pose_max_yellows_var)),
                    "repeat_pose_min_pose_frames": int(self._number(self.repeat_pose_min_pose_frames_var)),
                    "repeat_pose_min_head_confidence": float(self._number(self.repeat_pose_min_head_conf_var)),
                    "repeat_pose_min_yaw_delta_deg": float(self._number(self.repeat_pose_yaw_delta_var)),
                    "repeat_pose_min_pitch_delta_deg": float(self._number(self.repeat_pose_pitch_delta_var)),
                    "repeat_pose_min_center_shift": float(self._number(self.repeat_pose_center_shift_var)),
                    "repeat_pose_min_scale_change": float(self._number(self.repeat_pose_scale_change_var)),
                },
                "preview": {
                    "portrait_long_edge": int(self._number(self.preview_var)),
                    "group_long_edge": int(self._number(self.group_preview_var)),
                },
                "group": group_rules,
                "rejects": self._reject_config(),
                "xmp": {
                    "reject_label": self.reject_label_var.get().strip(),
                    "scheme": self.scheme_var.get(),
                    "existing_label_policy": self._label_policy_code(),
                    "custom_red": self.custom_red_var.get().strip() or "Select",
                    "custom_yellow": self.custom_yellow_var.get().strip() or "Second",
                },
                "runtime": {
                    "mode": self.mode_var.get(),
                    "choose_best": self.choose_var.get(), "mark_rejects": self.reject_var.get(),
                    "cache_limit_mb": CACHE_LIMITS[self.cache_limit_var.get()],
                    "cpu_workers": int(self._number(self.cpu_workers_var)),
                    "parallel_face_analysis": self._gpu_controls_active() and bool(self.parallel_face_analysis_var.get()),
                    "parallel_face_workers": self._gpu_number("parallel_face_workers", self.parallel_face_workers_var, int),
                    "gpu_memory_safe_mode": self._gpu_controls_active() and bool(self.gpu_memory_safe_mode_var.get()),
                    "gpu_session_mem_limit_gb": self._gpu_number("gpu_session_mem_limit_gb", self.gpu_session_mem_limit_gb_var, float),
                    "group_secondary_face_workers": self._gpu_number("group_secondary_face_workers", self.group_secondary_face_workers_var, int),
                    "group_gpu_recycle_every": self._gpu_number("group_gpu_recycle_every", self.group_gpu_recycle_every_var, int),
                },
            },
        )

    def _start(self):
        if self.worker is not None or self._closing:
            return
        folder = Path(self.folder_var.get().strip().strip('"'))
        if not folder.is_dir():
            messagebox.showerror("Photo Select AI", "Укажите существующую папку съёмки.")
            self._schedule_folder_validation(); return
        if not self._folder_is_valid:
            messagebox.showerror("Photo Select AI", "В выбранной папке не найдены поддерживаемые RAW/JPG/TIF/PSD файлы.")
            self._schedule_folder_validation(); return
        try:
            if not self._validate_settings():
                return
            cfg = self._current_config()
        except (tk.TclError, ValueError, TypeError, KeyError) as exc:
            messagebox.showerror("Настройки", f"Проверьте значения параметров.\n{exc}", parent=self)
            return
        self._job_rejects = cfg["runtime"]["mark_rejects"]
        self._job_choose = cfg["runtime"]["choose_best"]
        self.progress_var.set(0)
        self.progress_text_var.set("0.0%")
        self._last_gui_progress = 0.0
        self.history.configure(state="normal")
        self.history.delete("1.0", "end")
        self._measurements.clear()
        self.copy_times.configure(state="disabled")
        self.copy_notice.configure(text="")
        self._job_mode = "Группы" if self.mode_var.get() == "group" else "Портреты"
        self.history.configure(state="disabled")
        self._show_page("Работа")
        self.status_var.set("Подготовка анализа…")
        self.cancel_event.clear()
        self._set_running_state(True)
        mode_name = "групповой" if self.mode_var.get() == "group" else "портретный"
        if self.mode_var.get() == "group":
            profile_text = (
                f"YELLOW минимум/максимум: {cfg['group']['min_extra_candidates']}/{cfg['group']['max_extra_candidates']}\n"
                f"Взгляд в камеру: {'вкл' if self.group_camera_attention_var.get() else 'выкл'}\n"
            )
        else:
            profile_text = (
                f"Метод серий: {self.series_algorithm_var.get()}\n"
                f"Режим выбора: {self.repeat_pose_mode_var.get()}\n"
                f"Проверка пропущенных границ: {'вкл' if self.portrait_boundary_guard_var.get() else 'выкл'}\n"
                f"Профиль параметров серий: {self.series_profile_var.get()}\n"
            )
        perf = cfg["runtime"]
        self._append(
            f"\n=== Новый {mode_name} анализ ===\n"
            f"Папка: {folder}\n"
            f"Фотографий: {self._folder_photo_count}\n"
            f"Режим: {self.mode_var.get()}\n"
            f"{profile_text}"
            f"Предзагрузка: {self.cpu_workers_var.get()} поток(а); "
            f"параллельный InsightFace: {'вкл (' + str(perf['parallel_face_workers']) + ')' if perf['parallel_face_analysis'] else 'выкл'}\n"
            f"Защита VRAM: {'вкл — ' + format(perf['gpu_session_mem_limit_gb'], 'g') + ' ГБ/сессию, secondary ≤' + str(perf['group_secondary_face_workers']) if perf['gpu_memory_safe_mode'] else 'выкл'}\n"
        )
        self._save_current_ui_state()
        self.worker = threading.Thread(target=self._worker, args=(folder, cfg), daemon=False)
        self.worker.start()

    def _worker(self, folder: Path, cfg: dict):
        try:
            pipeline = AnalysisPipeline(
                cfg,
                cancel_event=self.cancel_event,
                progress=lambda p, m: self.events.put(("progress", (p, m, pipeline.processed_count, pipeline.analysis_rate))),
                message=lambda m: self.events.put(("message", m)),
            )
            stats, selections = pipeline.run(folder)
            self.events.put(("finished_at", monotonic()))
            self.events.put(("done", (stats, selections)))
        except CancelledError:
            self.events.put(("finished_at", monotonic()))
            self.events.put(("cancelled", None))
        except Exception as exc:
            self.events.put(("finished_at", monotonic()))
            self.events.put(("error", str(exc)))

    def _cancel(self):
        self.cancel_event.set()
        self.status_var.set("Отмена после текущего файла...")

    def _poll_events(self):
        try:
            for _ in range(100):
                kind, payload = self.events.get_nowait()
                if kind == "progress":
                    p, m, self._processed, self._analysis_rate = payload
                    try:
                        value = max(0.0, min(100.0, float(p)))
                    except (TypeError, ValueError):
                        value = self._last_gui_progress
                    # The pipeline already guarantees monotonic progress, but
                    # keep a GUI-side guard as well so queued/stale events can
                    # never make the bar jump backwards.
                    if value + 1e-9 < self._last_gui_progress:
                        continue
                    self._last_gui_progress = max(self._last_gui_progress, value)
                    self.progress_var.set(self._last_gui_progress)
                    self.progress_text_var.set(f"{self._last_gui_progress:.1f}%")
                    self.status_var.set(str(m))
                    self._show_history(f"{value:5.1f}%   {m}")
                elif kind == "message":
                    if str(payload).startswith(("Подготовка превью (", "Очередь превью:", "Кэш анализа:", "Сканирование и подготовка:", "Распознавание лиц:", "Основной анализ:", "Проверка брака:", "Из времени отбора на повторный анализ взгляда:", "Разделение серий и отбор:", "Запись результатов:")):
                        self._measurements.append(str(payload))
                        self.copy_times.configure(state="normal")
                    self._append(str(payload) + "\n")
                elif kind == "hardware":
                    summary, candidate = payload
                    self.hardware_var.set(summary)
                    self._cuda_candidate = candidate
                    self._apply_context_states()
                elif kind == "folder_validation":
                    token, count = payload
                    if token == self._folder_check_token:
                        self._folder_photo_count = int(count)
                        self._folder_is_valid = count > 0
                        if count > 0:
                            suffix = _photo_word(int(count))
                            self.folder_status_var.set(f"Найдено {count:,} {suffix} — можно запускать анализ".replace(",", " "))
                        else:
                            self.folder_status_var.set("Поддерживаемые фотографии не найдены")
                        self._apply_start_state()
                elif kind == "finished_at":
                    self._update_timing(payload)
                    self._started_at = None
                elif kind == "done":
                    stats, selections = payload
                    self.worker = None
                    self._set_running_state(False)
                    self.progress_var.set(100)
                    self.progress_text_var.set("100.0%")
                    self.status_var.set("Анализ завершён")
                    if selections:
                        self._append("\nПоследние выбранные кадры:\n")
                        for sel in selections[-20:]:
                            self._append(f"{sel.label_role.upper():6} {sel.photo.path.name} | {sel.score:.3f} | {sel.reason}\n")
                    summary = _stats_text(stats)
                    self._append(summary)
                    if getattr(stats, "run_mode", "portrait") == "group":
                        self.status_var.set(f"Готово: RED {stats.group_main_selected}, YELLOW {stats.group_extra_selected}")
                    else:
                        if stats.portrait_repeat_yellow_selected:
                            self.status_var.set(
                                f"Готово: RED {stats.portrait_selected}, YELLOW поз {stats.portrait_repeat_yellow_selected}"
                            )
                        else:
                            self.status_var.set(f"Готово: выбрано {stats.portrait_selected} портретов")
                    if self._job_rejects:
                        prefix = self.status_var.get() + " | " if self._job_choose else "Готово: "
                        self.status_var.set(prefix + f"Брак: {stats.rejects_marked}")
                    if stats.labels_preserved_selected:
                        self.status_var.set(self.status_var.get() + f" | Метки сохранены: {stats.labels_preserved_selected}")
                elif kind == "cancelled":
                    self.worker = None
                    self._set_running_state(False)
                    self.status_var.set("Отменено")
                    self._append("Анализ отменён пользователем.\n")
                elif kind == "error":
                    self.worker = None
                    self._set_running_state(False)
                    self.status_var.set("Ошибка")
                    self._append(f"ОШИБКА: {payload}\n")
                    messagebox.showerror("Photo Select AI", str(payload))
        except queue.Empty:
            pass
        self._update_timing()
        self.after(80, self._poll_events)

    def _set_running_state(self, running: bool):
        if running:
            self._started_at = monotonic()
            self._processed = 0
            self._analysis_rate = 0.0
            self._update_timing()
            self.clear_cache_btn.configure(state="disabled")
            self.start_btn.configure(state="disabled")
            self.cancel_btn.configure(state="normal")
            self.folder_entry.configure(state="disabled")
            self.browse_btn.configure(state="disabled")
        else:
            self._refresh_cache()
            self.cancel_btn.configure(state="disabled")
            self.folder_entry.configure(state="normal")
            self.browse_btn.configure(state="normal")
            self._apply_start_state()

    def _apply_start_state(self, force_disabled: bool = False):
        running = self.worker is not None or self._closing
        enabled = self._folder_is_valid and not running and not force_disabled
        if hasattr(self, "start_btn"):
            self.start_btn.configure(state="normal" if enabled else "disabled")

    def _history_popup(self, event):
        self.history.focus_set()
        self.history_menu.entryconfigure(0, state="normal" if self.history.tag_ranges("sel") else "disabled")
        self.history_menu.tk_popup(event.x_root, event.y_root)
        return "break"

    def _history_key(self, event):
        # Windows virtual keys are independent of the active keyboard layout.
        key = event.keysym.lower()
        if key in ("c", "cyrillic_es", "insert") or (self.tk.call("tk", "windowingsystem") == "win32" and event.keycode == 67):
            return self._copy_selection()
        if key in ("a", "cyrillic_ef") or (self.tk.call("tk", "windowingsystem") == "win32" and event.keycode == 65):
            return self._select_history()

    def _select_history(self, event=None):
        self.history.focus_set()
        self.history.tag_add("sel", "1.0", "end-1c")
        return "break"

    def _copy_selection(self, event=None):
        if self.history.tag_ranges("sel"):
            self._put_text(self.history.get("sel.first", "sel.last"))
        return "break"

    def _copy_history(self):
        self._put_text(self.history.get("1.0", "end-1c"))

    def _copy_times(self):
        self._put_text("\n".join([f"Photo Select AI {__version__} · {self._job_mode} · кадров: {self._processed}",
                                   *self._measurements, self.timing_var.get()]))

    def _put_text(self, text):
        if not text:
            return
        try:
            self.clipboard_clear()
            self.clipboard_append(text)
        except tk.TclError:
            messagebox.showerror("Копирование", "Буфер обмена недоступен. Повторите попытку.", parent=self)
            return
        self.copy_notice.configure(text="Скопировано")
        if self._notice_timer is not None:
            self.after_cancel(self._notice_timer)
        self._notice_timer = self.after(1800, lambda: self.copy_notice.configure(text=""))

    def _show_history(self, value: str):
        follow = self.history.yview()[1] >= 0.999
        self.history.configure(state="normal")
        self.history.insert("end", value + "\n")
        if int(self.history.index("end-1c").split(".")[0]) > 1200:
            self.history.delete("1.0", "201.0")
        if follow:
            self.history.see("end")
        self.history.configure(state="disabled")

    def _append(self, text: str):
        value = str(text).rstrip("\r\n")
        if value:
            logging.getLogger("photo_select_ai").info(value)
            self._show_history(value)

    def _reset_defaults(self):
        c = self.base_config; p = c["portrait"]
        self._applying_profile = True
        try:
            self.choose_var.set(c["runtime"].get("choose_best", True))
            self.reject_var.set(c["runtime"].get("mark_rejects", False))
            self._reset_reject_settings(save=False)
            self.mode_var.set(str(c.get("runtime", {}).get("mode", "portrait")))
            self.provider_var.set(str(c["analysis"].get("insightface_provider", "auto")))
            self.cuda_algo_var.set(str(c["analysis"].get("insightface_cuda_conv_algo", "HEURISTIC")))
            self.cuda_fallback_var.set(bool(c["analysis"].get("insightface_cuda_fallback_cpu", True)))
            self.cache_limit_var.set("1 ГБ")
            self.cpu_workers_var.set(max(1, min(8, int(c.get("runtime", {}).get("cpu_workers", 2) or 2))))
            self.parallel_face_analysis_var.set(bool(c.get("runtime", {}).get("parallel_face_analysis", False)))
            self.parallel_face_workers_var.set(max(2, min(4, int(c.get("runtime", {}).get("parallel_face_workers", 2) or 2))))
            self.gpu_memory_safe_mode_var.set(bool(c.get("runtime", {}).get("gpu_memory_safe_mode", True)))
            self.gpu_session_mem_limit_gb_var.set(max(3.0, min(16.0, float(c.get("runtime", {}).get("gpu_session_mem_limit_gb", 6.0) or 6.0))))
            self.group_secondary_face_workers_var.set(max(1, min(4, int(c.get("runtime", {}).get("group_secondary_face_workers", 2) or 2))))
            self.group_gpu_recycle_every_var.set(max(0, min(50, int(c.get("runtime", {}).get("group_gpu_recycle_every", 8) or 0))))
            self.preview_var.set(int(c["preview"]["portrait_long_edge"]))
            self.gap_var.set(float(c["series"]["max_gap_seconds"])); self.name_gap_var.set(int(c["series"]["max_filename_gap"])); self.min_frames_var.set(int(c["series"]["min_frames"]))
            self.series_algorithm_var.set(str(c["series"].get("portrait_algorithm", "dbscan"))); self.sequential_similarity_var.set(float(c["series"].get("portrait_same_person_similarity", 0.42))); self.sequential_confirm_frames_var.set(int(c["series"].get("portrait_break_confirm_frames", 2))); self.dbscan_distance_var.set(float(c["series"].get("portrait_dbscan_distance", 0.27))); self.dbscan_min_samples_var.set(int(c["series"].get("portrait_dbscan_min_samples", 2))); self.segment_merge_distance_var.set(float(c["series"].get("portrait_segment_merge_distance", 0.32))); self.min_confirmed_frames_var.set(int(c["series"].get("portrait_min_confirmed_frames", 2))); self.confirm_det_thresh_var.set(float(c["series"].get("portrait_confirm_det_thresh", 0.45))); self.confirm_face_min_pct_var.set(float(c["series"].get("portrait_confirm_min_face_fraction", 0.0005)) * 100.0); self.cross_merge_seconds_var.set(float(c["series"].get("portrait_cross_block_merge_seconds", 45.0))); self.cross_merge_distance_var.set(float(c["series"].get("portrait_cross_block_merge_distance", 0.30))); self.no_face_tolerance_var.set(int(c["series"].get("portrait_no_face_tolerance", 3))); self.portrait_boundary_guard_var.set(bool(c["series"].get("portrait_boundary_guard_enabled", False))); self.portrait_boundary_guard_window_var.set(int(c["series"].get("portrait_boundary_guard_window", 4))); self.portrait_boundary_guard_min_evidence_var.set(int(c["series"].get("portrait_boundary_guard_min_evidence", 2))); self.portrait_boundary_guard_distance_var.set(float(c["series"].get("portrait_boundary_guard_min_centroid_distance", 0.16))); self.portrait_boundary_guard_margin_var.set(float(c["series"].get("portrait_boundary_guard_min_identity_margin", 0.10)))
            self.repeat_pose_mode_var.set(PORTRAIT_REPEAT_CODES.get(str(p.get("repeat_pose_mode", "off")).lower(), PORTRAIT_REPEAT_CODES["off"]))
            self.repeat_pose_max_series_gap_var.set(int(p.get("repeat_pose_max_series_gap", 3))); self.repeat_pose_max_seconds_var.set(float(p.get("repeat_pose_max_seconds", 180.0))); self.repeat_pose_min_evidence_var.set(int(p.get("repeat_pose_min_evidence", 2))); self.repeat_pose_distance_var.set(float(p.get("repeat_pose_max_centroid_distance", 0.24))); self.repeat_pose_pair_similarity_var.set(float(p.get("repeat_pose_min_pair_similarity", 0.68))); self.repeat_pose_vote_fraction_var.set(float(p.get("repeat_pose_min_vote_fraction", 0.65))); self.repeat_pose_cohesion_var.set(float(p.get("repeat_pose_min_cohesion", 0.78))); self.repeat_pose_margin_var.set(float(p.get("repeat_pose_min_margin", 0.035))); self.repeat_pose_max_yellows_var.set(int(p.get("repeat_pose_max_yellows", 3))); self.repeat_pose_min_pose_frames_var.set(int(p.get("repeat_pose_min_pose_frames", 2))); self.repeat_pose_min_head_conf_var.set(float(p.get("repeat_pose_min_head_confidence", 0.30))); self.repeat_pose_yaw_delta_var.set(float(p.get("repeat_pose_min_yaw_delta_deg", 20.0))); self.repeat_pose_pitch_delta_var.set(float(p.get("repeat_pose_min_pitch_delta_deg", 16.0))); self.repeat_pose_center_shift_var.set(float(p.get("repeat_pose_min_center_shift", 0.11))); self.repeat_pose_scale_change_var.set(float(p.get("repeat_pose_min_scale_change", 0.32)))
            self.det_thresh_var.set(float(c["analysis"].get("insightface_det_thresh", 0.25))); self.det_size_portrait_var.set(int(c["analysis"].get("insightface_det_size_portrait", 640))); self.face_min_pct_var.set(float(c["analysis"].get("face_min_fraction", 0.0005)) * 100.0)
            self.group_preview_var.set(int(c["preview"].get("group_long_edge", 3200)))
            self.scheme_var.set(c["xmp"]["scheme"])
            self.label_policy_var.set(LABEL_POLICIES[existing_label_policy(c)])
            self.custom_red_var.set(c["xmp"]["custom_red"])
            self.custom_yellow_var.set(c["xmp"].get("custom_yellow", "Second"))
            self.reject_label_var.set(c["xmp"].get("reject_label", "Review"))
            self.group_head_turn_var.set(float(c.get("group", {}).get("max_head_turn_deg", 40.0)))
            self.group_min_people_var.set(int(c.get("group", {}).get("min_people", 4)))
            self.group_det_size_var.set(int(c.get("analysis", {}).get("insightface_det_size_group", 1024)))
            self.group_det_thresh_var.set(float(c.get("analysis", {}).get("insightface_det_thresh_group", 0.22)))
            self.group_min_face_pct_var.set(float(c.get("group", {}).get("min_track_face_fraction", 0.00035)) * 100.0)
            self.group_camera_attention_var.set(bool(c.get("group", {}).get("camera_attention_enabled", False)))
            self.group_camera_attention_shortlist_var.set(int(c.get("group", {}).get("camera_attention_shortlist", 5)))
            self.group_camera_attention_preview_var.set(int(c.get("group", {}).get("camera_attention_preview_long_edge", 4800)))
            self.group_camera_attention_det_size_var.set(int(c.get("group", {}).get("camera_attention_det_size", 1280)))
            self.group_camera_attention_min_eye_px_var.set(float(c.get("group", {}).get("camera_attention_min_eye_px", 14.0)))
            self.group_min_extra_var.set(int(c.get("group", {}).get("min_extra_candidates", 1)))
            self.group_max_extra_var.set(int(c.get("group", {}).get("max_extra_candidates", 3)))
            self.group_find_candidates_var.set(bool(c.get("group", {}).get("find_headswap_candidates", True)))
            self.eye_threshold_var.set(float(c["analysis"]["eye_open_threshold"]))
            pref_code = c.get("analysis", {}).get("portrait_preference_model", "public")
            self.portrait_preference_model_var.set(
                _normalize_preference_model_label(pref_code, self.personal_preference_available)
            )
            self.series_profile_var.set(self._infer_series_profile())
        finally:
            self._applying_profile = False
        self._update_profile_descriptions()
        self.status_var.set("Рекомендуемые настройки восстановлены")
        self._save_current_ui_state()

    def _detect_hardware(self):
        hw = detect_hardware()
        providers = ", ".join(hw.onnx_providers) if hw.onnx_providers else "ORT unavailable"
        self.events.put(("hardware", (f"{hw.summary} | ONNX: {providers}", hw.cuda_candidate)))

    def _save_current_ui_state(self):
        fields = {
            "state_version": UI_STATE_VERSION,
            "reject_sharpness_preset": self.reject_sharpness_preset_var,
            "group_head_turn": self.group_head_turn_var,
            "choose_best": self.choose_var,
            "mark_rejects": self.reject_var,
            "reject_label": self.reject_label_var,
            "folder": self.folder_var,
            "mode": self.mode_var,
            "preview": self.preview_var,
            "group_preview": self.group_preview_var,
            "scheme": self.scheme_var,
            "existing_label_policy": self._label_policy_code(),
            "custom_red": self.custom_red_var,
            "custom_yellow": self.custom_yellow_var,
            "group_min_people": self.group_min_people_var,
            "group_min_extra": self.group_min_extra_var,
            "group_max_extra": self.group_max_extra_var,
            "group_find_candidates": self.group_find_candidates_var,
            "group_det_size": self.group_det_size_var,
            "group_det_thresh": self.group_det_thresh_var,
            "group_min_face_pct": self.group_min_face_pct_var,
            "group_camera_attention": self.group_camera_attention_var,
            "group_camera_attention_shortlist": self.group_camera_attention_shortlist_var,
            "group_camera_attention_preview": self.group_camera_attention_preview_var,
            "group_camera_attention_det_size": self.group_camera_attention_det_size_var,
            "group_camera_attention_min_eye_px": self.group_camera_attention_min_eye_px_var,
            "insightface_provider": self.provider_var,
            "cuda_conv_algo": self.cuda_algo_var,
            "cuda_fallback": self.cuda_fallback_var,
            "cache_limit": self.cache_limit_var,
            "cpu_workers": self.cpu_workers_var,
            "parallel_face_analysis": self.parallel_face_analysis_var,
            "parallel_face_workers": self.parallel_face_workers_var,
            "gpu_memory_safe_mode": self.gpu_memory_safe_mode_var,
            "gpu_session_mem_limit_gb": self.gpu_session_mem_limit_gb_var,
            "group_secondary_face_workers": self.group_secondary_face_workers_var,
            "group_gpu_recycle_every": self.group_gpu_recycle_every_var,
            "gap": self.gap_var,
            "name_gap": self.name_gap_var,
            "min_frames": self.min_frames_var,
            "series_algorithm": self.series_algorithm_var,
            "sequential_similarity": self.sequential_similarity_var,
            "sequential_confirm_frames": self.sequential_confirm_frames_var,
            "dbscan_distance": self.dbscan_distance_var,
            "dbscan_min_samples": self.dbscan_min_samples_var,
            "segment_merge_distance": self.segment_merge_distance_var,
            "min_confirmed_frames": self.min_confirmed_frames_var,
            "confirm_det_thresh": self.confirm_det_thresh_var,
            "confirm_face_min_pct": self.confirm_face_min_pct_var,
            "cross_merge_seconds": self.cross_merge_seconds_var,
            "cross_merge_distance": self.cross_merge_distance_var,
            "no_face_tolerance": self.no_face_tolerance_var,
            "portrait_boundary_guard": self.portrait_boundary_guard_var,
            "portrait_boundary_guard_window": self.portrait_boundary_guard_window_var,
            "portrait_boundary_guard_min_evidence": self.portrait_boundary_guard_min_evidence_var,
            "portrait_boundary_guard_distance": self.portrait_boundary_guard_distance_var,
            "portrait_boundary_guard_margin": self.portrait_boundary_guard_margin_var,
            "repeat_pose_mode": self._repeat_pose_mode_code(),
            "repeat_pose_max_series_gap": self.repeat_pose_max_series_gap_var,
            "repeat_pose_max_seconds": self.repeat_pose_max_seconds_var,
            "repeat_pose_min_evidence": self.repeat_pose_min_evidence_var,
            "repeat_pose_distance": self.repeat_pose_distance_var,
            "repeat_pose_pair_similarity": self.repeat_pose_pair_similarity_var,
            "repeat_pose_vote_fraction": self.repeat_pose_vote_fraction_var,
            "repeat_pose_cohesion": self.repeat_pose_cohesion_var,
            "repeat_pose_margin": self.repeat_pose_margin_var,
            "repeat_pose_max_yellows": self.repeat_pose_max_yellows_var,
            "repeat_pose_min_pose_frames": self.repeat_pose_min_pose_frames_var,
            "repeat_pose_min_head_conf": self.repeat_pose_min_head_conf_var,
            "repeat_pose_yaw_delta": self.repeat_pose_yaw_delta_var,
            "repeat_pose_pitch_delta": self.repeat_pose_pitch_delta_var,
            "repeat_pose_center_shift": self.repeat_pose_center_shift_var,
            "repeat_pose_scale_change": self.repeat_pose_scale_change_var,
            "insightface_det_thresh": self.det_thresh_var,
            "det_size_portrait": self.det_size_portrait_var,
            "face_min_pct": self.face_min_pct_var,
            "eye_threshold": self.eye_threshold_var,
            "portrait_preference_model": self._portrait_preference_model_code(),
        }
        fields.update({f"reject_option_{key}": var for key, var in self.reject_option_vars.items()})
        state = {}
        for key, field in fields.items():
            try:
                state[key] = field.get() if isinstance(field, tk.Variable) else field
            except tk.TclError:
                # A partially edited number must not discard the other settings.
                if key in self.state_data:
                    state[key] = self.state_data[key]
        try:
            save_ui_state(state)
        except OSError as exc:
            logging.getLogger("photo_select_ai").exception("Could not save UI settings")
            messagebox.showwarning("Настройки", f"Не удалось сохранить настройки.\n{exc}", parent=self)
        else:
            self.state_data = state

    def _on_close(self):
        if self._closing:
            return
        self._closing = True
        self.cancel_event.set()
        self._save_current_ui_state()
        self._finish_close()

    def _finish_close(self):
        # The worker ignores cancellation once metadata writes have started.
        # Leave Tk running until it has released the files and sent its result.
        if self.worker is not None:
            self.start_btn.configure(state="disabled")
            self.cancel_btn.configure(state="disabled")
            self.status_var.set("Завершение работы. Ожидание закрытия файлов…")
            self.after(150, self._finish_close)
            return
        self.destroy()


def _mapping_close(current: dict[str, object], profile: dict[str, object], tol: float = 1e-6) -> bool:
    for key, expected in profile.items():
        actual = current.get(key)
        if isinstance(expected, bool):
            if bool(actual) != expected:
                return False
        elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
            try:
                if abs(float(actual) - float(expected)) > tol:
                    return False
            except (TypeError, ValueError):
                return False
        elif actual != expected:
            return False
    return True


def _photo_word(count: int) -> str:
    n = abs(count) % 100
    n1 = n % 10
    if 10 < n < 20:
        return "фотографий"
    if n1 == 1:
        return "фотография"
    if 1 < n1 < 5:
        return "фотографии"
    return "фотографий"


def _stats_text(stats) -> str:
    scan_text = (
        "--- Сканирование ---\n"
        f"EXIF-чтений: {stats.scan_exif_reads}\n"
        f"Попаданий в EXIF-кэш: {stats.scan_exif_cache_hits}\n"
        f"Время из EXIF: {stats.scan_time_from_exif}\n"
        f"Время из файла (mtime): {stats.scan_time_from_file}\n"
        f"Порядок по имени: {stats.scan_order_from_name}\n"
        f"Ошибок EXIF: {stats.scan_exif_failures}\n"
        f"Файлов пропущено при сканировании: {stats.scan_files_skipped}\n"
        f"RAW+JPEG пар обработано как один кадр: {stats.raw_jpeg_pairs_collapsed}\n\n"
        "--- RAW preview ---\n"
        f"rawpy/LibRaw preview: {stats.raw_preview_rawpy}\n"
        f"JPEG из RAW-контейнера: {stats.raw_preview_embedded_jpeg}\n"
        f"demosaic: {stats.raw_preview_demosaic}\n\n"
    )
    if getattr(stats, "run_mode", "portrait") == "group":
        return (
            "===== ИТОГ АНАЛИЗА =====\n"
            f"Файлов найдено: {stats.files_found}\n"
            f"Файлов проанализировано: {stats.files_analyzed}\n\n"
            + scan_text
            + f"Обработано групповых серий: {stats.group_series}\n"
            f"Выбрано RED-групп: {stats.group_main_selected}\n"
            f"Выбрано YELLOW-кандидатов: {stats.group_extra_selected}\n"
            f"Серий без выбора: {stats.series_without_selection}\n\n"
            "--- Диагностика групп ---\n"
            f"Предварительных временных блоков: {stats.candidate_series}\n"
            f"Групповых серий после фильтрации: {stats.refined_series}\n"
            f"Отброшено слабых/негрупповых блоков: {stats.weak_series_rejected}\n"
            f"Людей учтено в составах групп: {stats.group_tracks_confirmed}\n"
            f"Объединено частей одной физической группы: {stats.group_blocks_merged}\n"
            f"Проблем на RED — глаза: {stats.group_eye_problems}\n"
            f"Проблем на RED — лицо не найдено: {stats.group_missing_problems}\n"
            f"Проблем на RED — резкость глаз/лица: {stats.group_sharpness_problems}\n"
            f"Проблем на RED — техническое качество: {stats.group_quality_problems}\n"
            f"Проблем на RED — поворот головы: {stats.group_pose_problems}\n"
            f"Проверка взгляда — серий с надёжными данными: {stats.group_camera_attention_series}\n"
            f"Проверка взгляда — лиц оценено на RED: {stats.group_camera_attention_known}\n"
            f"Проверка взгляда — уверенно смотрят в сторону на RED: {stats.group_camera_attention_away}\n"
            f"Проблем закрыто целевыми YELLOW: {stats.group_problems_covered}\n"
            f"Резервных YELLOW добавлено: {stats.group_backup_candidates}\n"
            f"Проблем без подходящего дубля: {stats.group_problems_unresolved}\n"
            f"Слишком коротких серий пропущено: {stats.skipped_short_series}\n"
            f"Кадров без обнаруженного лица: {stats.frames_without_faces}\n\n"
            "--- Метки ---\n"
            f"Ресурсов с удалёнными метками: {stats.labels_cleared_before_run}\n"
            f"Выбранных ресурсов с сохранённой меткой: {stats.labels_preserved_selected}\n"
            f"Меток записано: {stats.xmp_written}\n"
            f"  Встроено в исходные файлы: {stats.embedded_xmp_written}\n"
            f"    из них JPG/JPEG: {stats.jpeg_embedded_written}\n"
            f"  Sidecar XMP: {stats.sidecar_xmp_written}\n"
            f"Ошибок финальной записи меток: {stats.metadata_errors}\n"
            f"Ошибок анализа: {stats.analysis_errors}\n"
            "========================="
        )
    return (
        "===== ИТОГ АНАЛИЗА =====\n"
        f"Файлов найдено: {stats.files_found}\n"
        f"Файлов проанализировано: {stats.files_analyzed}\n\n"
        + scan_text
        + f"Обработано портретных серий: {stats.portrait_series}\n"
        f"Выбрано RED-портретов: {stats.portrait_selected}\n"
        f"Выбрано YELLOW разных поз: {stats.portrait_repeat_yellow_selected}\n"
        f"Найдено детей в режиме поз: {stats.portrait_repeat_children}\n"
        f"Связано повторных серий одного ребёнка: {stats.portrait_repeat_links}\n"
        f"Неоднозначных identity-связей отклонено: {stats.portrait_repeat_ambiguous}\n"
        f"Серий без выбранного кадра: {stats.series_without_selection}\n\n"
        "--- Диагностика серий ---\n"
        f"Предварительных временных блоков: {stats.candidate_series}\n"
        f"Серий после распознавания лиц: {stats.refined_series}\n"
        f"Объединено соседних фрагментов: {stats.local_fragments_merged}\n"
        f"Объединено серий через паузу: {stats.cross_block_series_merged}\n"
        f"Страховка — предложено спорных границ: {stats.portrait_boundary_guard_proposals}\n"
        f"Страховка — восстановлено пропущенных границ: {stats.portrait_boundary_guard_splits}\n"
        f"Отброшено слабых/случайных серий: {stats.weak_series_rejected}\n"
        f"Слишком коротких серий пропущено: {stats.skipped_short_series}\n"
        f"Кадров без обнаруженного лица: {stats.frames_without_faces}\n\n"
        "--- Метки ---\n"
        f"Ресурсов с удалёнными метками: {stats.labels_cleared_before_run}\n"
        f"Выбранных ресурсов с сохранённой меткой: {stats.labels_preserved_selected}\n"
        f"Меток записано: {stats.xmp_written}\n"
        f"  Встроено в исходные файлы: {stats.embedded_xmp_written}\n"
        f"    из них JPG/JPEG: {stats.jpeg_embedded_written}\n"
        f"  Sidecar XMP: {stats.sidecar_xmp_written}\n"
        f"Ошибок финальной записи меток: {stats.metadata_errors}\n"
        f"Ошибок анализа: {stats.analysis_errors}\n"
        "========================="
    )
