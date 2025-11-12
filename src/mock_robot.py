import time
from .integrated_safety_system import IntegratedSafetySystem



class MockRobotController:
    """Mock robot controller for demonstration"""
    
    def __init__(self):
        self.velocity = 0.0
        self.motors_powered = True
        self.brakes_engaged = False
    
    def emergency_stop(self):
        self.velocity = 0.0
        return True
    
    def engage_brakes(self):
        self.brakes_engaged = True
        return True
    
    def power_off_motors(self):
        self.motors_powered = False
        return True
    
    def decelerate(self, rate):
        self.velocity = max(0, self.velocity - rate * 0.1)
        return True
    
    def set_speed_factor(self, factor):
        self.velocity *= factor
        return True
    
    def get_velocity(self):
        return self.velocity

def main():
    """
    Main application demonstrating the safety system
    """
    # Initialize robot controller
    robot_controller = MockRobotController()
    
    # Initialize safety system
    # In practice, use actual camera IDs
    safety_system = IntegratedSafetySystem(
        camera_ids=[0],  # Using default camera
        robot_controller=robot_controller
    )
    
    # Start monitoring
    safety_system.start_monitoring()
    
    try:
        # Simulate operation
        print("Safety system running. Press Ctrl+C to stop.")
        print("-" * 50)
        
        while True:
            # Display metrics
            metrics = safety_system.get_metrics_summary()
            print(f"\rState: {metrics['current_state']} | "
                  f"Stops: {metrics['total_stops']} | "
                  f"E-Stops: {metrics['emergency_stops']} | "
                  f"Avg Response: {metrics['avg_response_time_ms']:.1f}ms",
                  end="")
            
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n\nShutting down safety system...")
        safety_system.stop_monitoring()
        
        # Final metrics
        print("\nFinal Safety Metrics:")
        final_metrics = safety_system.get_metrics_summary()
        for key, value in final_metrics.items():
            print(f"  {key}: {value}")

if __name__ == "__main__":
    main()