"""Centralized ModelManager for YOLOv8 object, pose, and custom bull anatomy models."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from ultralytics import YOLO

from app.config import settings
from app.schemas.models import ModelInfo, ModelsStatusResponse
from app.utils.file_utils import ensure_within_directory
from app.utils.logging_utils import logger


class ModelManager:
    """Thread-safe centralized manager for loading and caching YOLO models."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loaded_models: Dict[str, YOLO] = {}
        self._load_errors: Dict[str, str] = {}

    def resolve_device(self, requested: str = "auto") -> str:
        if requested == "cpu":
            return "cpu"
        if requested == "cuda":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    def resolve_model_path(self, role: str, model_name: Optional[str] = None) -> Path:
        if role == "pose" and (model_name in (None, "", "yolov8n-pose.pt", "rtmpose_m.onnx")):
            rtm_pose = settings.RTMPOSE_MODEL_DIR / "models" / "rtmpose_m.onnx"
            rtm_det = settings.RTMPOSE_MODEL_DIR / "models" / "rtmdet_nano_person.onnx"
            if rtm_pose.exists() and rtm_det.exists():
                return rtm_pose
        if role in ("anatomy", "foul") and (model_name in (None, "", "best.pt", "rfdetr-large.onnx")):
            v2d_onnx = settings.RFDETR_V2D_DIR / "rfdetr-large.onnx"
            if v2d_onnx.exists():
                return v2d_onnx
        if model_name:
            # Check custom_models_dir first, then models_dir
            for base in (settings.custom_models_dir, settings.MODELS_DIR):
                candidate = base / Path(model_name).name
                try:
                    ensure_within_directory(settings.MODELS_DIR, candidate)
                    if candidate.exists():
                        return candidate
                except ValueError:
                    pass
        if role == "object":
            return settings.OBJECT_MODEL_PATH
        if role == "pose":
            rtm_pose = settings.RTMPOSE_MODEL_DIR / "models" / "rtmpose_m.onnx"
            rtm_det = settings.RTMPOSE_MODEL_DIR / "models" / "rtmdet_nano_person.onnx"
            if rtm_pose.exists() and rtm_det.exists():
                return rtm_pose
            return settings.POSE_MODEL_PATH
        if role == "anatomy":
            v2d_onnx = settings.RFDETR_V2D_DIR / "rfdetr-large.onnx"
            if v2d_onnx.exists():
                return v2d_onnx
            if settings.ANATOMY_MODEL_PATH.exists():
                return settings.ANATOMY_MODEL_PATH
            rfdetr_default = settings.MODELS_DIR / "rfdetr_large_v1.pth"
            if rfdetr_default.exists():
                return rfdetr_default
            return settings.ANATOMY_MODEL_PATH
        if role == "foul":
            v2d_onnx = settings.RFDETR_V2D_DIR / "rfdetr-large.onnx"
            if v2d_onnx.exists():
                return v2d_onnx
            if settings.FOUL_MODEL_PATH.exists():
                return settings.FOUL_MODEL_PATH
            rfdetr_default = settings.MODELS_DIR / "rfdetr_large_v1.pth"
            if rfdetr_default.exists():
                return rfdetr_default
            return settings.FOUL_MODEL_PATH
        if role == "breed":
            return settings.BREED_MODEL_DIR / "models" / "dinov2_encoder.onnx"
        raise ValueError(f"Unknown model role: {role}")

    def load_model(self, role: str, model_name: Optional[str] = None) -> Optional[Any]:
        path = self.resolve_model_path(role, model_name)
        if role == "breed":
            clf_path = settings.BREED_MODEL_DIR / "models" / "breed_classifier.onnx"
            role_key = f"{role}:{path.resolve()}"
            if not (path.exists() and clf_path.exists()):
                msg = f"Breed classifier package missing under: {settings.BREED_MODEL_DIR}"
                self._load_errors[role_key] = msg
                logger.warning(msg)
                return None
            with self._lock:
                if role_key in self._loaded_models:
                    return self._loaded_models[role_key]
                try:
                    from app.inference.breed_classifier import BreedClassifier

                    clf = BreedClassifier(settings.BREED_MODEL_DIR)
                    self._loaded_models[role_key] = clf
                    self._loaded_models[f"file:{path.resolve()}"] = clf
                    self._load_errors.pop(role_key, None)
                    return clf
                except Exception as exc:
                    msg = f"Failed to load breed classifier: {exc}"
                    self._load_errors[role_key] = msg
                    logger.exception(msg)
                    return None
        if not path.exists():
            cache_key = f"{role}:{path.resolve()}"
            msg = f"Model file missing for role '{role}': {path}"
            self._load_errors[cache_key] = msg
            if role in ("anatomy", "foul"):
                logger.warning(msg)
            else:
                logger.error(msg)
            return None

        resolved_key = f"file:{path.resolve()}"
        role_key = f"{role}:{path.resolve()}"
        with self._lock:
            if resolved_key in self._loaded_models:
                model = self._loaded_models[resolved_key]
                self._loaded_models[role_key] = model
                self._load_errors.pop(role_key, None)
                return model
            try:
                if not torch.cuda.is_available():
                    torch.set_num_threads(min(4, os.cpu_count() or 4))
                if role == "pose" and path.name == "rtmpose_m.onnx":
                    from app.inference.rtmpose_adapter import ORTRTMPoseModel

                    model = ORTRTMPoseModel(
                        handover_dir=settings.RTMPOSE_MODEL_DIR,
                        prefer_gpu=(self.resolve_device("auto") != "cpu"),
                    )
                elif path.suffix.lower() == ".pth" or (
                    role in ("anatomy", "foul") and path.suffix.lower() == ".onnx"
                ):
                    from app.inference.rfdetr_adapter import RFDETRDetectorWrapper

                    model = RFDETRDetectorWrapper(
                        checkpoint_path=path,
                        resolution=896 if "v2d" in str(path).lower() else 704,
                        device=self.resolve_device("auto"),
                    )
                else:
                    model = YOLO(str(path))
                self._loaded_models[resolved_key] = model
                self._loaded_models[role_key] = model
                self._load_errors.pop(role_key, None)
                logger.info("Loaded %s model from %s (names=%s)", role, path, getattr(model, "names", {}))
                return model
            except Exception as exc:
                msg = f"Failed to load {role} model ({path.name}): {exc}"
                self._load_errors[role_key] = msg
                logger.exception(msg)
                return None

    def get_fast_cpu_model(self, role: str, model_name: Optional[str], imgsz: int) -> Optional[Any]:
        """Return pre-exported direct ONNXRuntime model on CPU when resolution matches for high throughput."""
        base_name = Path(model_name).name if model_name else ""
        if role == "object" and base_name in ("", "yolov8n.pt") and imgsz in (320, 416):
            onnx_path = settings.MODELS_DIR / f"yolov8n_{imgsz}.onnx"
            kind = "detect"
        elif role == "pose" and base_name in ("", "yolov8n-pose.pt") and imgsz == 320:
            # Prefer RTMDet-Nano + RTMPose-M ONNX handover when installed
            if (settings.RTMPOSE_MODEL_DIR / "models" / "rtmpose_m.onnx").exists():
                return self.load_model("pose", model_name)
            onnx_path = settings.MODELS_DIR / "yolov8n-pose_320.onnx"
            kind = "pose"
        else:
            return None

        if not onnx_path.exists():
            return None
        cache_key = f"ort:{role}:{onnx_path.resolve()}"
        with self._lock:
            if cache_key in self._loaded_models:
                return self._loaded_models[cache_key]
            try:
                if kind == "detect":
                    from app.inference.onnx_runner import ORTYoloDetectModel

                    base_yolo = self._loaded_models.get(f"{role}:{self.resolve_model_path(role, model_name).resolve()}")
                    base_names = getattr(base_yolo, "names", None) if base_yolo else None
                    model: Any = ORTYoloDetectModel(onnx_path, imgsz=imgsz, names=base_names)
                else:
                    from app.inference.onnx_runner import ORTYoloPoseModel

                    model = ORTYoloPoseModel(onnx_path, imgsz=imgsz)
                self._loaded_models[cache_key] = model
                logger.info("Loaded direct ONNXRuntime %s model from %s (imgsz=%d)", role, onnx_path, imgsz)
                return model
            except Exception as exc:
                logger.warning("Failed to load ONNXRuntime %s (%s): %s", role, onnx_path, exc)
                return None

    def get_model_names(self, role: str, model_name: Optional[str] = None) -> Dict[int, str]:
        model = self.load_model(role, model_name)
        if model is None:
            return {}
        names = getattr(model, "names", {}) or {}
        return {int(k): str(v) for k, v in names.items()}

    def list_custom_models(self) -> List[str]:
        found: List[str] = []
        if settings.custom_models_dir.exists():
            found.extend(p.name for p in settings.custom_models_dir.glob("*.pt"))
            found.extend(p.name for p in settings.custom_models_dir.glob("*.pth"))
        if settings.MODELS_DIR.exists():
            for p in settings.MODELS_DIR.glob("*.pth"):
                found.append(p.name)
        return sorted(set(found))

    def get_model_info(self, role: str, model_name: Optional[str] = None) -> ModelInfo:
        path = self.resolve_model_path(role, model_name)
        cache_key = f"{role}:{path.resolve()}"
        available = path.exists()
        loaded = cache_key in self._loaded_models
        class_names: Dict[int, str] = {}
        error = self._load_errors.get(cache_key)

        if available and not loaded and error is None:
            # Inspect metadata lazily
            model = self.load_model(role, model_name)
            loaded = model is not None
            error = self._load_errors.get(cache_key)

        if cache_key in self._loaded_models:
            raw_names = getattr(self._loaded_models[cache_key], "names", {}) or {}
            class_names = {int(k): str(v) for k, v in raw_names.items()}

        descriptions = {
            "object": "Normal object detector (bull detection + person detection)",
            "pose": "Human body pose estimation (tamer wrist contact & holding action)",
            "anatomy": "Bull anatomy & foul detector (bull_hump=Good; horn/tail/hind_legs=Foul)",
            "foul": "Foul detection model (bull_horn, bull_tail, bull_hind_legs violations)",
            "breed": "DINOv2-Small + LinearSVC ONNX cattle breed classifier (Bargur, Kangayam, Pulikulam, Umblachery, Other)",
        }

        if not available and role == "anatomy" and not error:
            error = (
                "Custom bull anatomy/horn model (models/best.pt) not attached yet. "
                "Horn-tamer detection is pending until uploaded."
            )
        if not available and role == "foul" and not error:
            error = (
                "Custom foul detection model (models/foul_model.pt) not attached yet. "
                "Foul detection is pending until uploaded."
            )
        if not available and role == "breed" and not error:
            error = "DINOv2 cattle breed classifier package missing under models/breed_classifier/."

        return ModelInfo(
            role=role,  # type: ignore[arg-type]
            name=path.name,
            path=str(path),
            available=available,
            loaded=loaded,
            class_names=class_names,
            description=descriptions.get(role, ""),
            error=error,
        )

    def get_status(
        self,
        object_model_name: Optional[str] = None,
        pose_model_name: Optional[str] = None,
        anatomy_model_name: Optional[str] = None,
        foul_model_name: Optional[str] = None,
    ) -> ModelsStatusResponse:
        obj_info = self.get_model_info("object", object_model_name)
        pose_info = self.get_model_info("pose", pose_model_name)
        anat_info = self.get_model_info("anatomy", anatomy_model_name)
        foul_info = self.get_model_info("foul", foul_model_name)
        breed_info = self.get_model_info("breed")
        return ModelsStatusResponse(
            object_model=obj_info,
            pose_model=pose_info,
            anatomy_model=anat_info,
            foul_model=foul_info,
            breed_model=breed_info,
            custom_models=self.list_custom_models(),
            anatomy_available=anat_info.available and anat_info.loaded,
            foul_available=foul_info.available and foul_info.loaded,
            breed_available=breed_info.available and breed_info.loaded,
        )

    def predict_with_oom_fallback(
        self, model: YOLO, frame: Any, conf: float, imgsz: int, device: str, classes: Optional[List[int]] = None
    ) -> Tuple[Any, str]:
        """Run model.predict with automatic CPU fallback if CUDA runs out of memory."""
        kwargs: Dict[str, Any] = {
            "source": frame,
            "conf": conf,
            "imgsz": imgsz,
            "device": device,
            "verbose": False,
        }
        if classes is not None:
            kwargs["classes"] = classes
        try:
            results = model.predict(**kwargs)
            return results, device
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and device != "cpu":
                logger.warning("CUDA OOM encountered; clearing cache and falling back to CPU.")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                kwargs["device"] = "cpu"
                results = model.predict(**kwargs)
                return results, "cpu"
            raise


_model_manager: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager()
    return _model_manager
