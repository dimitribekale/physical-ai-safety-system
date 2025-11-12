import torch
import numpy as np
from PIL import Image
from collections import deque
from typing import List, Dict, Tuple
from .safety_system import SafetyZone, SafetyLevel
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForCausalLM, AutoProcessor


class PhysicalReasoningModule:
    """
    Implements physical common sense reasoning from Cosmos-Reason1
    """
    
    def __init__(self,
                 robot_position: np.ndarray,
                 safety_zones: SafetyZone,
                 device="cuda"):
        self.robot_position = robot_position
        self.safety_zones = safety_zones
        self.reasoning_history = deque(maxlen=100)

        self.model_id = "nvidia/Cosmos-Reason1-7B"
        self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).to(device)
        self.DEVICE = device
    
    def analyze_spatial_relationship(self, 
                                    human_positions: List[np.ndarray],
                                    robot_position: np.ndarray) -> Dict:
        """
        Analyze spatial relationships between humans and robot
        Implements Space ontology from the paper
        """
        analysis = {
            'distances': [],
            'zones': [],
            'directions': [],
            'collision_risk': False
        }
        
        for human_pos in human_positions:
            # Calculate Euclidean distance
            distance = np.linalg.norm(human_pos - robot_position)
            analysis['distances'].append(distance)
            
            # Determine safety zone
            if distance < self.safety_zones.emergency_zone:
                zone = SafetyLevel.EMERGENCY
                analysis['collision_risk'] = True
            elif distance < self.safety_zones.critical_zone:
                zone = SafetyLevel.CRITICAL
            elif distance < self.safety_zones.warning_zone:
                zone = SafetyLevel.WARNING
            else:
                zone = SafetyLevel.SAFE
            
            analysis['zones'].append(zone)
            
            # Calculate direction vector
            direction = (human_pos - robot_position) / (distance + 1e-6)
            analysis['directions'].append(direction)
        
        return analysis
    
    def predict_collision(self, 
                         human_trajectory: np.ndarray,
                         robot_trajectory: np.ndarray,
                         time_horizon: float = 2.0) -> Tuple[bool, float]:
        """
        Predict potential collisions
        Implements Time: Causality from the paper
        """
        min_distance = float('inf')
        collision_time = -1
        collision_threshold = 0.5  # meters
        
        # Check each time step
        for t, (human_pos, robot_pos) in enumerate(zip(human_trajectory, robot_trajectory)):
            distance = np.linalg.norm(human_pos - robot_pos)
            
            if distance < min_distance:
                min_distance = distance
                
            if distance < collision_threshold:
                collision_time = t * (time_horizon / len(human_trajectory))
                return True, collision_time
        
        return False, -1
    
    def generate_reasoning_chain(self, 
                            scene_data: Dict,
                            safety_analysis: Dict,
                            image_path: str) -> str:
        """
        Generate chain-of-thought reasoning using Cosmos-Reason1
        """
        text_content = ""

        # Context
        if scene_data.get('humans_detected', 0) > 0:
            text_content += f"Detected {scene_data['humans_detected']} human(s) in the robot's workspace.\n"
            for i, zone in enumerate(safety_analysis['zones']):
                distance = safety_analysis['distances'][i]
                text_content += f"Human {i+1} is {distance:.2f}m away in the {zone.value.upper()} zone.\n"
            if safety_analysis['collision_risk']:
                text_content += "There is a high risk of collision.\n" 
        else:
            text_content += "No humans detected in the workspace.\n"

        text_content += "Based on the image and the data, what is the safest action for the robot to take? Provide a step-by-step reasoning chain.\n<think>"

        
        with Image.open(image_path) as image:
            # model inputs
            messages = [{"role": "user", "content": text_content}]
            inputs = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(self.DEVICE)

            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(prompt, return_tensors="pt").to(self.DEVICE)

            image_inputs, _, _ = process_vision_info(messages, return_video_kwargs=True)
            image_tensor = image_inputs.to(self.DEVICE, dtype=torch.bfloat16)

            # Generate response
            gen_kwargs = {"max_new_tokens": 1024, "do_sample": False}

            with torch.no_grad():
                output_ids = self.model.generate(inputs, images=image_tensor, **gen_kwargs)
                prompt_len = inputs.input_ids.shape[1]
                response_ids = output_ids[:, inputs.shape[1]:]
                response = self.processor.decode(response_ids[0], skip_special_tokens=True)

        if "<think>" in response and "</think>" in response:
            chain_of_thought = response
        else:
            # If tags are missing, we wrap the whole response
            chain_of_thought = f"<think>\n{response}\n</think>"
   
        self.reasoning_history.append(chain_of_thought)
   
        return chain_of_thought