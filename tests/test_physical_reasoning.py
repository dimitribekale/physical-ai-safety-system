import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
import numpy as np
from PIL import Image
from unittest.mock import patch, MagicMock
from src.physical_reasoning import PhysicalReasoningModule
from src.safety_system import SafetyZone, SafetyLevel

def create_dummy_image(path="dummy_image.png"):
    if not os.path.exists(path):
        img = Image.new('RGB', (100, 100), color= 'red')
        img.save(path)
    return path

# Delete the dumy image after the test
@pytest.fixture(scope="session", autouse=True)
def cleanup(request):
    """Cleanup a testing file once the test is done"""
    def remove_file():
        path = "dummy_image.png"
        if os.path.exists(path):
            os.remove(path)
    request.addfinalizer(remove_file)

@pytest.fixture
def mocked_reasoning_module():
    """
    This fixture creates an instance of PhysicalReasoningModule
    with the HuggingFace model and tokenizer mocked.
"""
    with patch('src.physical_reasoning.AutoTokenizer.from_pretrained') as mock_tokenizer, \
         patch('src.physical_reasoning.AutoModelForCausalLM.from_pretrained') as mock_model:

        # Configure the mock tokenizer
        mock_tokenizer.return_value = MagicMock()

        # Configure the mock model
        mock_model_instance = MagicMock()
        # This is the fake response our "model" will generate
        fake_response = "<think>The human is too close. Action: Emergency Stop.</think>"

        # The model's generate function returns token IDs, so we mock that
        mock_output_ids = MagicMock()

        # We need to mock the tokenizer's decode method to return our fake response
        mock_tokenizer.return_value.decode.return_value = fake_response

        # The generate method returns a tensor of IDs
        mock_model_instance.generate.return_value = mock_output_ids

        mock_model.return_value = mock_model_instance

        # Initialize the module
        safety_zones = SafetyZone(warning_zone=2.0, critical_zone=1.0, emergency_zone=0.5)
        reasoning_module = PhysicalReasoningModule(robot_position=np.array([0, 0]),safety_zones=safety_zones, device="cpu")

        # We also need to mock the tokenizer on the instance
        reasoning_module.tokenizer = mock_tokenizer.return_value
        yield reasoning_module

def test_generate_reasoning_chain_with_mock_model(mocked_reasoning_module):
    """
    Tests the generate_reasoning_chain method to ensure it processes
    the mocked model's output correctly.
    """
    # 1. Arrange: Set up the test data
    scene_data = {'humans_detected': 1}
    safety_analysis = {
            'distances': [0.4],
        'zones': [SafetyLevel.EMERGENCY],
        'collision_risk': True
    }
    dummy_image_path = create_dummy_image()

    # 2. Act: Call the method under test
    chain_of_thought = mocked_reasoning_module.generate_reasoning_chain(
        scene_data,
        safety_analysis,
        dummy_image_path
    )

    # 3. Assert: Check if the output is correct
    expected_output = "<think>The human is too close. Action: Emergency Stop.</think>"
    assert chain_of_thought == expected_output

    # Check that the model's generate function was called
    mocked_reasoning_module.model.generate.assert_called_once()

    # Check that the reasoning was added to history
    assert len(mocked_reasoning_module.reasoning_history) == 1
    assert mocked_reasoning_module.reasoning_history[0] == expected_output

@pytest.mark.slow
def test_generate_reasoning_with_real_model():
    """
    Tests the full reasoning pipeline with the actual Cosmos-Reason1 model.
    """
    # 1. Arrange: Set up the test data
    # IMPORTANT: Use the absolute path to your image
    image_path = r"C:\Users\bekal\OneDrive\Desktop\LAB\Physical-AI\COSMOS\data\test_image.png"

    # Check if the image exists before running the test
    if not os.path.exists(image_path):
        pytest.skip(f"Test image not found at {image_path}")

    # This data simulates the scenario in the image: a human has entered the emergency zone.
    scene_data = {'humans_detected': 1}
    safety_analysis = {
        'distances': [0.4],
        'zones': [SafetyLevel.EMERGENCY],
        'collision_risk': True
    }

    # Initialize the real module. This will download the model if not cached.
    # Using device="cpu" is possible but will be extremely slow.
    safety_zones = SafetyZone(warning_zone=2.0, critical_zone=1.0, emergency_zone=0.5)
    reasoning_module = PhysicalReasoningModule(
        robot_position=np.array([0, 0]),
        safety_zones=safety_zones,
        device="cuda" # Assumes a CUDA-enabled GPU
    )

    # 2. Act: Call the method under test
    chain_of_thought = reasoning_module.generate_reasoning_chain(
        scene_data,
        safety_analysis,
        image_path
    )

    # 3. Assert and Print: Check the output
    print("\n--- Model Reasoning Chain ---")
    print(chain_of_thought)
    print("---------------------------\n")

    assert isinstance(chain_of_thought, str)
    assert "<think>" in chain_of_thought
    assert "</think>" in chain_of_thought
    assert len(chain_of_thought) > 20 