# COSMOS: Physical AI Safety System

This project demonstrates an advanced safety system for a physical AI, such as a robotic arm, operating in a shared human-robot workspace. It leverages a multi-modal Large Language Model (NVIDIA's `Cosmos-Reason1-7B`) to perform embodied reasoning, combining visual data from a camera with spatial data to make real-time safety decisions.

## Core Features

- **Mock Robot Simulation**: A simulated robot controller (`MockRobotController`) that mimics the behavior of a real robot, including actions like moving, slowing down, and performing an emergency stop.
- **Layered Safety Zones**: Implements a multi-layered safety perimeter around the robot, including `WARNING`, `CRITICAL`, and `EMERGENCY` zones.
- **AI-Powered Reasoning**: Utilizes the `nvidia/Cosmos-Reason1-7B` model to analyze a scene (via an image) and sensor data (human/robot positions). It generates a "chain-of-thought" reasoning process to assess risks.
- **Integrated Control Loop**: An `IntegratedSafetySystem` ties together the perception, reasoning, and action modules to create a full sense-plan-act loop.

## Project Structure

```
COSMOS/
├── src/
│   ├── physical_reasoning.py   # Core module for loading and querying the Cosmos-Reason1-7B model.
│   ├── safety_system.py        # Defines safety levels, zones, and robot states.
│   ├── embodied_reasoning.py   # Determines the appropriate safety action based on AI reasoning.
│   ├── integrated_safety_system.py # Main class that integrates all modules.
│   ├── mock_robot.py           # The simulated robot controller.
│   └── qwen_vl_utils.py        # Utility script required for the vision model.
├── tests/
│   ├── test_mock_robot.py      # Unit tests for the safety logic (mocked).
│   └── test_physical_reasoning.py # Tests for the reasoning module, including a real model test.
├── data/
│   └── test_image.png          # Example image for testing.
└── README.md                   # This file.
```

## Setup and Installation

1.  **Create a Virtual Environment** (Recommended):
    ```bash
    python -m venv env
    source env/bin/activate  # On Windows, use `env\Scripts\activate`
    ```

2.  **Install Dependencies**:
    This project requires several libraries. You can install them using pip.
    
    *   **Core Libraries**: `transformers`, `numpy`, `Pillow`
    *   **AI & ML Framework**: `torch`, `torchvision` (ensure it's a version compatible with your GPU/CUDA setup if applicable).
    *   **Testing**: `pytest`

    ```bash
    pip install transformers numpy Pillow torch torchvision pytest
    ```
    *Note: For GPU acceleration, it is highly recommended to follow the official PyTorch installation guide for your specific CUDA version.*

## How to Run Tests

This project uses `pytest` for testing. Tests are separated into fast (mocked) tests and slow tests that load the actual AI model.

1.  **Run Fast Unit Tests**:
    These tests are mocked and do not require a GPU or network connection. They run quickly and verify the core logic.
    ```bash
    pytest
    ```

2.  **Run the Real Model Test**:
    This test loads the full `Cosmos-Reason1-7B` model to process a real image. It is slow and requires a powerful GPU with CUDA.
    
    *The first time you run this, it will download several gigabytes of model data.*
    ```bash
    pytest -s -k "test_generate_reasoning_with_real_model"
    ```
    The `-s` flag ensures you can see the printed output (the model's reasoning chain).

## Example Usage

To see the system in action, you can create a `main.py` file and use the `IntegratedSafetySystem` like this:

```python
# main.py
import numpy as np
from src.integrated_safety_system import IntegratedSafetySystem
from src.safety_system import SafetyZone

def run_demonstration():
    """
    Demonstrates a full run of the safety system.
    """
    print("Initializing safety system...")
    
    # Configuration
    image_path = "data/test_image.png" # Path to the image of the scene
    safety_zones = SafetyZone(warning_zone=2.0, critical_zone=1.0, emergency_zone=0.5)
    
    # This will load the AI model, which may take time and memory.
    # Assumes a CUDA-enabled GPU is available.
    system = IntegratedSafetySystem(safety_zones=safety_zones, device="cuda")
    
    print("System initialized. Running safety check...")

    # Simulate sensor data: one human detected at 0.4 meters.
    human_positions = [np.array([0.4, 0.1])] 
    robot_position = np.array([0, 0])

    # Run the main safety loop
    system.run_safety_check(human_positions, robot_position, image_path)
    
    # Print the last action taken by the robot
    print(f"\nFinal Robot State: {system.robot_controller.get_state()}")
    
    # Print the last reasoning chain from the AI model
    if system.reasoning_module.reasoning_history:
        print("\n--- Last AI Reasoning Chain ---")
        print(system.reasoning_module.reasoning_history[-1])
        print("-----------------------------")

if __name__ == "__main__":
    run_demonstration()
```

You can run this file from your terminal:
```bash
python main.py
```
This will load the model, process the image and data, print the AI's reasoning, and show the final state of the robot.
