import logging
from enum import Enum
from dataclasses import dataclass

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
safety_logger = logging.getLogger('SafetySystem')

class SafetyLevel(Enum):
    """Safety levels for the robotic system"""
    SAFE = "safe"
    WARNING = "warning"
    CRITICAL = "critical"
    EMERGENCY = "emergency"

class RobotState(Enum):
    """Robot operational states"""
    OPERATING = "operating"
    SLOWING = "slowing"
    STOPPED = "stopped"
    EMERGENCY_STOP = "emergency_stop"
    WAITING = "waiting"

@dataclass
class SafetyZone:
    """Define safety zones around the robot"""
    emergency_zone: float = 0.5  # meters
    critical_zone: float = 1.0   # meters
    warning_zone: float = 2.0    # meters
    monitoring_zone: float = 3.0 # meters