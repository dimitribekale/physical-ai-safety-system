import time
import threading
import numpy as np
from collections import deque
from typing import List, Dict
from .vision_perception import VisionPerceptionModule
from .physical_reasoning import PhysicalReasoningModule
from .embodied_reasoning import EmbodiedSafetyController
from .safety_system import SafetyZone, safety_logger 



class IntegratedSafetySystem:
    """
    Main safety system integrating all modules
    Inspired by Cosmos-Reason1's architecture
    """
    
    def __init__(self, camera_ids: List[int], robot_controller):
        # Initialize modules
        self.vision_module = VisionPerceptionModule(camera_ids)
        self.reasoning_module = PhysicalReasoningModule(
            robot_position=np.array([0, 0, 0]),
            safety_zones=SafetyZone()
        )
        self.safety_controller = EmbodiedSafetyController(robot_controller)
        
        # System state
        self.running = False
        self.monitoring_thread = None
        self.update_rate = 30  # Hz
        
        # Safety metrics
        self.metrics = {
            'total_stops': 0,
            'emergency_stops': 0,
            'false_positives': 0,
            'response_times': deque(maxlen=1000)
        }
    
    def start_monitoring(self):
        """Start the safety monitoring system"""
        self.running = True
        self.monitoring_thread = threading.Thread(target=self._monitoring_loop)
        self.monitoring_thread.start()
        safety_logger.info("Safety monitoring system started")
    
    def stop_monitoring(self):
        """Stop the safety monitoring system"""
        self.running = False
        if self.monitoring_thread:
            self.monitoring_thread.join()
        safety_logger.info("Safety monitoring system stopped")
    
    def _monitoring_loop(self):
        """Main monitoring loop"""
        while self.running:
            start_time = time.time()
            
            try:
                # Step 1: Capture and process vision data
                scene_data = self._capture_scene()
                
                # Step 2: Detect and track humans
                humans = self._detect_and_track_humans(scene_data)
                
                # Step 3: Analyze safety situation
                safety_analysis = self._analyze_safety(humans)
                
                # Step 4: Generate reasoning chain
                reasoning = self.reasoning_module.generate_reasoning_chain(
                    {'humans_detected': len(humans)},
                    safety_analysis
                )
                
                # Step 5: Determine and execute action
                action = self.safety_controller.determine_safety_action(
                    safety_analysis, reasoning
                )
                
                if action['type'] != 'continue':
                    success = self.safety_controller.execute_safety_action(action)
                    
                    # Verify action completion
                    if not self.safety_controller.verify_safety_state():
                        safety_logger.error("Safety action verification failed!")
                        # Attempt emergency stop as fallback
                        self.safety_controller.execute_safety_action({
                            'type': 'emergency_stop',
                            'parameters': {'brake': True, 'power_off': True}
                        })
                    
                    # Update metrics
                    self._update_metrics(action, start_time)
                
                # Maintain update rate
                elapsed = time.time() - start_time
                sleep_time = max(0, (1.0 / self.update_rate) - elapsed)
                time.sleep(sleep_time)
                
            except Exception as e:
                safety_logger.error(f"Error in monitoring loop: {e}")
                # Fail-safe: emergency stop
                self.safety_controller.execute_safety_action({
                    'type': 'emergency_stop',
                    'parameters': {'brake': True, 'power_off': True}
                })
    
    def _capture_scene(self) -> Dict:
        """Capture scene from all cameras"""
        frames = {}
        for cam_id, camera in self.vision_module.cameras.items():
            ret, frame = camera.read()
            if ret:
                frames[cam_id] = frame
        return frames
    
    def _detect_and_track_humans(self, scene_data: Dict) -> List[Dict]:
        """Process scene data to detect and track humans"""
        all_humans = []
        
        for cam_id, frame in scene_data.items():
            detections = self.vision_module.detect_humans(frame)
            tracked = self.vision_module.track_humans(detections)
            all_humans.extend(tracked)
        
        return all_humans
    
    def _analyze_safety(self, humans: List[Dict]) -> Dict:
        """Analyze safety based on detected humans"""
        if not humans:
            return {
                'distances': [],
                'zones': [],
                'directions': [],
                'collision_risk': False
            }
        
        human_positions = [h['position_3d'] for h in humans]
        robot_position = self.reasoning_module.robot_position
        
        analysis = self.reasoning_module.analyze_spatial_relationship(
            human_positions, robot_position
        )
        
        # Check for collision predictions
        for human in humans:
            if 'trajectory' in human:
                # Mock robot trajectory (stationary for safety)
                robot_trajectory = np.tile(robot_position, (len(human['trajectory']), 1))
                
                collision, time_to_collision = self.reasoning_module.predict_collision(
                    human['trajectory'], robot_trajectory
                )
                
                if collision:
                    analysis['collision_risk'] = True
                    analysis['time_to_collision'] = time_to_collision
        
        return analysis
    
    def _update_metrics(self, action: Dict, start_time: float):
        """Update safety metrics"""
        response_time = time.time() - start_time
        self.metrics['response_times'].append(response_time)
        
        if action['type'] == 'emergency_stop':
            self.metrics['emergency_stops'] += 1
            self.metrics['total_stops'] += 1
        elif action['type'] in ['controlled_stop', 'reduce_speed']:
            self.metrics['total_stops'] += 1
    
    def get_metrics_summary(self) -> Dict:
        """Get summary of safety metrics"""
        avg_response_time = np.mean(self.metrics['response_times']) if self.metrics['response_times'] else 0
        
        return {
            'total_stops': self.metrics['total_stops'],
            'emergency_stops': self.metrics['emergency_stops'],
            'false_positive_rate': self.metrics['false_positives'] / max(1, self.metrics['total_stops']),
            'avg_response_time_ms': avg_response_time * 1000,
            'current_state': self.safety_controller.current_state.value
        }
    