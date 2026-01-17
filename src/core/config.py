"""Configuration management for the entrance monitoring system."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from dotenv import load_dotenv

from src.core.exceptions import ConfigurationError
from src.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class CameraLineConfig:
    """Configuration for a camera's crossing line."""
    start: Tuple[int, int] = (100, 360)
    end: Tuple[int, int] = (1180, 360)
    direction: str = "down"


@dataclass
class CameraConfig:
    """Configuration for a single camera."""
    id: str = "cam_default"
    name: str = "Default Camera"
    source: str = "0"
    width: int = 1280
    height: int = 720
    fps: int = 30
    buffer_size: int = 3
    line: CameraLineConfig = field(default_factory=CameraLineConfig)
    enabled: bool = True
    camera_type: str = "entry"  # entry or exit


@dataclass
class DetectionConfig:
    """Person detection configuration."""
    model: str = "yolov8s.pt"
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.45
    device: str = "cuda:0"
    input_size: int = 640


@dataclass
class TrackingConfig:
    """ByteTrack tracker configuration."""
    max_age: int = 30
    min_hits: int = 3
    iou_threshold: float = 0.3
    high_threshold: float = 0.5
    low_threshold: float = 0.1


@dataclass
class LineCrossingConfig:
    """Line crossing detection configuration."""
    cooldown_frames: int = 60
    min_trajectory_length: int = 3


@dataclass
class FaceDetectionConfig:
    """Face detection configuration."""
    enabled: bool = True
    model: str = "buffalo_l"
    detection_threshold: float = 0.5
    capture_window: int = 15


@dataclass
class FaceRecognitionConfig:
    """Face recognition configuration."""
    enabled: bool = True
    similarity_threshold: float = 0.5
    identity_db_path: str = "data/identities.pkl"
    unknown_prefix: str = "Unknown"


@dataclass
class DatabaseConfig:
    """Supabase database configuration."""
    enabled: bool = False
    supabase_url: str = ""
    supabase_key: str = ""
    batch_size: int = 10
    flush_interval: float = 5.0
    retry_attempts: int = 3
    offline_queue_path: str = "data/offline_events.json"
    sync_faces_to_cloud: bool = True


@dataclass
class APIConfig:
    """FastAPI server configuration."""
    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: List[str] = field(default_factory=lambda: ["http://localhost:3000"])
    websocket_path: str = "/ws/stream"


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    file: str = "logs/entrance_monitor.log"
    rotation: str = "10 MB"
    retention: str = "7 days"


@dataclass
class VisualizationConfig:
    """Visualization configuration."""
    enabled: bool = True
    show_tracks: bool = True
    show_line: bool = True
    show_fps: bool = True
    show_counts: bool = True
    window_name: str = "Entrance Monitor"
    output_video: Optional[str] = None


@dataclass
class PathsConfig:
    """File paths configuration."""
    data_dir: str = "data"
    models_dir: str = "data/models"
    logs_dir: str = "logs"
    faces_dir: str = "data/faces"


@dataclass
class Config:
    """Main configuration container."""
    cameras: Dict[str, CameraConfig] = field(default_factory=dict)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    line_crossing: LineCrossingConfig = field(default_factory=LineCrossingConfig)
    face_detection: FaceDetectionConfig = field(default_factory=FaceDetectionConfig)
    face_recognition: FaceRecognitionConfig = field(default_factory=FaceRecognitionConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    api: APIConfig = field(default_factory=APIConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    def get_enabled_cameras(self) -> Dict[str, CameraConfig]:
        """Get only enabled cameras."""
        return {k: v for k, v in self.cameras.items() if v.enabled}

    def get_camera(self, camera_type: str) -> Optional[CameraConfig]:
        """Get camera by type (entry/exit)."""
        return self.cameras.get(camera_type)

    def get_entry_camera(self) -> Optional[CameraConfig]:
        """Get the entry camera configuration."""
        return self.cameras.get("entry")

    def get_exit_camera(self) -> Optional[CameraConfig]:
        """Get the exit camera configuration."""
        return self.cameras.get("exit")


def _expand_env_vars(value: str) -> str:
    """Expand environment variables in string values."""
    if not isinstance(value, str):
        return value

    # Match ${VAR_NAME} pattern
    pattern = r'\$\{([^}]+)\}'
    matches = re.findall(pattern, value)

    for match in matches:
        env_value = os.environ.get(match, "")
        value = value.replace(f"${{{match}}}", env_value)

    return value


def _process_config_values(config: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively process config values to expand environment variables."""
    processed = {}
    for key, value in config.items():
        if isinstance(value, dict):
            processed[key] = _process_config_values(value)
        elif isinstance(value, list):
            processed[key] = [
                _process_config_values(item) if isinstance(item, dict)
                else _expand_env_vars(item) if isinstance(item, str)
                else item
                for item in value
            ]
        elif isinstance(value, str):
            processed[key] = _expand_env_vars(value)
        else:
            processed[key] = value
    return processed


def _parse_line_config(data: Dict[str, Any]) -> CameraLineConfig:
    """Parse line configuration from dict."""
    return CameraLineConfig(
        start=tuple(data.get("start", [100, 360])),
        end=tuple(data.get("end", [1180, 360])),
        direction=data.get("direction", "down")
    )


def _parse_camera_config(data: Dict[str, Any], camera_type: str) -> CameraConfig:
    """Parse camera configuration from dict."""
    line_data = data.get("line", {})
    line_config = _parse_line_config(line_data)

    return CameraConfig(
        id=data.get("id", f"cam_{camera_type}"),
        name=data.get("name", f"{camera_type.title()} Camera"),
        source=str(data.get("source", "0")),
        width=data.get("width", 1280),
        height=data.get("height", 720),
        fps=data.get("fps", 30),
        buffer_size=data.get("buffer_size", 3),
        line=line_config,
        enabled=data.get("enabled", True),
        camera_type=camera_type
    )


def load_config(config_path: str = "config/config.yaml") -> Config:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to configuration file

    Returns:
        Config object with all settings

    Raises:
        ConfigurationError: If config file cannot be loaded
    """
    load_dotenv()

    config_file = Path(config_path)

    if not config_file.exists():
        logger.warning(f"Config file not found at {config_path}, using defaults")
        # Create default config with single camera
        default_cam = CameraConfig()
        return Config(cameras={"entry": default_cam})

    try:
        with open(config_file, "r", encoding="utf-8") as f:
            raw_config = yaml.safe_load(f) or {}
    except yaml.YAMLError as e:
        raise ConfigurationError(f"Failed to parse config file: {e}")
    except IOError as e:
        raise ConfigurationError(f"Failed to read config file: {e}")

    # Expand environment variables
    config_data = _process_config_values(raw_config)

    # Parse cameras
    cameras_data = config_data.get("cameras", {})
    cameras = {}

    for cam_type in ["entry", "exit"]:
        if cam_type in cameras_data:
            cameras[cam_type] = _parse_camera_config(cameras_data[cam_type], cam_type)

    # If no cameras defined, create default
    if not cameras:
        cameras["entry"] = CameraConfig()

    # Parse detection config
    det_data = config_data.get("detection", {})
    detection = DetectionConfig(
        model=det_data.get("model", "yolov8s.pt"),
        confidence_threshold=det_data.get("confidence_threshold", 0.5),
        nms_threshold=det_data.get("nms_threshold", 0.45),
        device=det_data.get("device", "cuda:0"),
        input_size=det_data.get("input_size", 640)
    )

    # Parse tracking config
    track_data = config_data.get("tracking", {})
    tracking = TrackingConfig(
        max_age=track_data.get("max_age", 30),
        min_hits=track_data.get("min_hits", 3),
        iou_threshold=track_data.get("iou_threshold", 0.3),
        high_threshold=track_data.get("high_threshold", 0.5),
        low_threshold=track_data.get("low_threshold", 0.1)
    )

    # Parse line crossing config
    lc_data = config_data.get("line_crossing", {})
    line_crossing = LineCrossingConfig(
        cooldown_frames=lc_data.get("cooldown_frames", 60),
        min_trajectory_length=lc_data.get("min_trajectory_length", 3)
    )

    # Parse face detection config
    fd_data = config_data.get("face_detection", {})
    face_detection = FaceDetectionConfig(
        enabled=fd_data.get("enabled", True),
        model=fd_data.get("model", "buffalo_l"),
        detection_threshold=fd_data.get("detection_threshold", 0.5),
        capture_window=fd_data.get("capture_window", 15)
    )

    # Parse face recognition config
    fr_data = config_data.get("face_recognition", {})
    face_recognition = FaceRecognitionConfig(
        enabled=fr_data.get("enabled", True),
        similarity_threshold=fr_data.get("similarity_threshold", 0.5),
        identity_db_path=fr_data.get("identity_db_path", "data/identities.pkl"),
        unknown_prefix=fr_data.get("unknown_prefix", "Unknown")
    )

    # Parse database config
    db_data = config_data.get("database", {})
    database = DatabaseConfig(
        enabled=db_data.get("enabled", False),
        supabase_url=db_data.get("supabase_url", ""),
        supabase_key=db_data.get("supabase_key", ""),
        batch_size=db_data.get("batch_size", 10),
        flush_interval=db_data.get("flush_interval", 5.0),
        retry_attempts=db_data.get("retry_attempts", 3),
        offline_queue_path=db_data.get("offline_queue_path", "data/offline_events.json"),
        sync_faces_to_cloud=db_data.get("sync_faces_to_cloud", True)
    )

    # Parse API config
    api_data = config_data.get("api", {})
    api = APIConfig(
        enabled=api_data.get("enabled", True),
        host=api_data.get("host", "0.0.0.0"),
        port=api_data.get("port", 8000),
        cors_origins=api_data.get("cors_origins", ["http://localhost:3000"]),
        websocket_path=api_data.get("websocket_path", "/ws/stream")
    )

    # Parse logging config
    log_data = config_data.get("logging", {})
    logging_config = LoggingConfig(
        level=log_data.get("level", "INFO"),
        file=log_data.get("file", "logs/entrance_monitor.log"),
        rotation=log_data.get("rotation", "10 MB"),
        retention=log_data.get("retention", "7 days")
    )

    # Parse visualization config
    viz_data = config_data.get("visualization", {})
    visualization = VisualizationConfig(
        enabled=viz_data.get("enabled", True),
        show_tracks=viz_data.get("show_tracks", True),
        show_line=viz_data.get("show_line", True),
        show_fps=viz_data.get("show_fps", True),
        show_counts=viz_data.get("show_counts", True),
        window_name=viz_data.get("window_name", "Entrance Monitor"),
        output_video=viz_data.get("output_video")
    )

    # Parse paths config
    paths_data = config_data.get("paths", {})
    paths = PathsConfig(
        data_dir=paths_data.get("data_dir", "data"),
        models_dir=paths_data.get("models_dir", "data/models"),
        logs_dir=paths_data.get("logs_dir", "logs"),
        faces_dir=paths_data.get("faces_dir", "data/faces")
    )

    config = Config(
        cameras=cameras,
        detection=detection,
        tracking=tracking,
        line_crossing=line_crossing,
        face_detection=face_detection,
        face_recognition=face_recognition,
        database=database,
        api=api,
        logging=logging_config,
        visualization=visualization,
        paths=paths
    )

    logger.info(f"Configuration loaded from {config_path}")
    logger.info(f"Cameras configured: {list(cameras.keys())}")

    return config


def ensure_directories(config: Config) -> None:
    """Create required directories if they don't exist."""
    directories = [
        config.paths.data_dir,
        config.paths.models_dir,
        config.paths.logs_dir,
        config.paths.faces_dir,
    ]

    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)


# Global config instance
_config: Optional[Config] = None


def get_config(config_path: str = "config/config.yaml") -> Config:
    """
    Get the global configuration instance.

    Args:
        config_path: Path to config file (only used on first call)

    Returns:
        Config instance
    """
    global _config
    if _config is None:
        _config = load_config(config_path)
        ensure_directories(_config)
    return _config


def reload_config(config_path: str = "config/config.yaml") -> Config:
    """
    Force reload configuration from file.

    Args:
        config_path: Path to config file

    Returns:
        New Config instance
    """
    global _config
    _config = load_config(config_path)
    ensure_directories(_config)
    return _config
