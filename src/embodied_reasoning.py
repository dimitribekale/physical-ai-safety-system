import time
from collections import deque
from .safety_system import SafetyLevel, RobotState, safety_logger
from typing import Dict


class EmbodiedSafetyController:
    """
    Implements embodied reasoning for safety-critical decisions
    """
    
    def __init__(self, robot_controller):
        self.robot_controller = robot_controller
        self.current_state = RobotState.STOPPED
        self.action_history = deque(maxlen=100)
        self.safety_verified = False
    
    def determine_safety_action(self, 
                               safety_analysis: Dict,
                               reasoning_chain: str) -> Dict:
        """
        Determine appropriate safety action based on analysis
        Implements action affordance from the paper
        """
        action = {
            'type': None,
            'parameters': {},
            'reasoning': reasoning_chain
        }
        
        # Check most critical zone present
        if not safety_analysis['zones']:
            action['type'] = 'continue'
            action['parameters'] = {'speed': 1.0}
            return action
        
        most_critical = min(safety_analysis['zones'], 
                          key=lambda x: [SafetyLevel.EMERGENCY, 
                                       SafetyLevel.CRITICAL,
                                       SafetyLevel.WARNING, 
                                       SafetyLevel.SAFE].index(x))
        
        if most_critical == SafetyLevel.EMERGENCY:
            action['type'] = 'emergency_stop'
            action['parameters'] = {
                'deceleration': 'maximum',
                'brake': True,
                'power_off': True
            }
        elif most_critical == SafetyLevel.CRITICAL:
            action['type'] = 'controlled_stop'
            action['parameters'] = {
                'deceleration': 5.0,  # m/s^2
                'brake': True,
                'power_off': False
            }
        elif most_critical == SafetyLevel.WARNING:
            action['type'] = 'reduce_speed'
            action['parameters'] = {
                'speed_factor': 0.3,
                'monitor': True
            }
        else:
            action['type'] = 'continue'
            action['parameters'] = {'speed': 1.0}
        
        return action
    
    def execute_safety_action(self, action: Dict) -> bool:
        """
        Execute the determined safety action
        Implements task-completion verification from the paper
        """
        success = False
        
        try:
            if action['type'] == 'emergency_stop':
                success = self._emergency_stop(action['parameters'])
                self.current_state = RobotState.EMERGENCY_STOP
                
            elif action['type'] == 'controlled_stop':
                success = self._controlled_stop(action['parameters'])
                self.current_state = RobotState.STOPPED
                
            elif action['type'] == 'reduce_speed':
                success = self._reduce_speed(action['parameters'])
                self.current_state = RobotState.SLOWING
                
            elif action['type'] == 'continue':
                success = True
                self.current_state = RobotState.OPERATING
            
            # Log action
            self.action_history.append({
                'timestamp': time.time(),
                'action': action,
                'success': success,
                'state': self.current_state
            })
            
            safety_logger.info(f"Executed action: {action['type']}, Success: {success}")
            
        except Exception as e:
            safety_logger.error(f"Failed to execute action: {e}")
            # Fail-safe: attempt emergency stop
            self._emergency_stop({'brake': True, 'power_off': True})
            
        return success
    
    def _emergency_stop(self, parameters: Dict) -> bool:
        """Execute emergency stop"""
        try:
            # Send emergency stop command to robot
            self.robot_controller.emergency_stop()
            
            if parameters.get('brake', True):
                self.robot_controller.engage_brakes()
            
            if parameters.get('power_off', False):
                self.robot_controller.power_off_motors()
            
            return True
        except:
            return False
    
    def _controlled_stop(self, parameters: Dict) -> bool:
        """Execute controlled deceleration"""
        try:
            decel_rate = parameters.get('deceleration', 3.0)
            self.robot_controller.decelerate(decel_rate)
            
            if parameters.get('brake', False):
                self.robot_controller.engage_brakes()
            
            return True
        except:
            return False
    
    def _reduce_speed(self, parameters: Dict) -> bool:
        """Reduce operating speed"""
        try:
            speed_factor = parameters.get('speed_factor', 0.5)
            self.robot_controller.set_speed_factor(speed_factor)
            return True
        except:
            return False
    
    def verify_safety_state(self) -> bool:
        """
        Verify that safety action was successfully completed
        Implements task-completion verification
        """
        if self.current_state == RobotState.EMERGENCY_STOP:
            # Verify robot has stopped
            return self.robot_controller.get_velocity() < 0.01
        
        elif self.current_state == RobotState.STOPPED:
            return self.robot_controller.get_velocity() < 0.1
        
        return True