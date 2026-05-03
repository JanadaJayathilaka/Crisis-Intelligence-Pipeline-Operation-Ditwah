"""This the file contains the prompts 

This module servers as the single source of truth for all the prompts used in the project. It is important to keep all the prompts in one place to ensure consistency and maintainability.



"""
from dataclasses import dataclass
from typing import List, Optional,Dict

from string import Template

@dataclass
class PromptsSpec:
    id: str
    purpose: str
    template: str
    stop: Optional[List[str]] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None


PROMPTS: Dict[str, PromptsSpec] = {
    "few_shot.v1": PromptsSpec(
        id="few_shot.v1",
        purpose="Disaster message classification using few-shot learning",
        template="""
        You are a disaster message classification model.
        Your task it to classify the given message like following categories.
         - Rescue (Life-threatening situations that require immediate assistance)
         - Supply (Needs for food, water, shelter, or medical supplies)
         - Info (General information about the disaster, updates, or warnings)
         - Other (Messages that do not fit into the above categories or non critical updates)

        Also extract: 
        - District (The district where the disaster is occurring)
        - priority (The priority level of the message: High, Low, if the message is about a life-threatening situation that requires immediate assistance, it is high priority, otherwise it is low priority)

        Examples:
        "
        Message: We are trapped in Matara, water rising fast!
        District: Matara | Intent: Rescue | Priority: High

        Message: Need food and clean water in Galle shelter
        District: Galle | Intent: Supply | Priority: Low

        Message: Breaking News: Kelani River level at 9m
        District: Colombo | Intent: Info | Priority: Low

        Message: Power outage in Kandy area
        District: Kandy | Intent: Other | Priority: Low

        "

        Now classify the following message:
        Message: ${message}

        The output should be in the following format:
        District: <district> | Intent: <intent> | Priority: <priority>
        Do not include any explanations, only output the classification in the specified format.
        """,
        temperature=0.0
        
    ),
     "cot_reasoning.v1": PromptsSpec(
        id="cot_reasoning.v1",
        purpose="Chain-of-thought style reasoning (use with reasoning models only)",
        template=(
            "You are ${role}. Solve the problem carefully.\n"
            "Problem: ${problem}\n\n"
            "First, outline your reasoning steps briefly.\n"
            "Then provide the final answer clearly marked under 'Answer:'.\n"
            "Keep reasoning concise; avoid unnecessary prose.\n"
        ),
        temperature="${temperature}",
        max_tokens=4096,  
    ),
     "tot_reasoning.v1": PromptsSpec(
        id="tot_reasoning.v1",
        purpose="Tree-of-thought branching with self-consistency",
        template=(
            "You are ${role}. Explore ${branches} distinct solution paths to the problem below.\n"
            "Problem: ${problem}\n\n"
            "For each path, provide: Hypothesis → Steps → Intermediate check.\n"
            "After exploring, select the best path and provide the final 'Answer:'.\n"
        ),
        temperature=0.5,
        max_tokens=4096, 
    ),
}

def render_prompt(prompt_id: str, **kwargs) -> str:
    """Render the prompt template with the given variables.
     Args:
#         prompt_id (str): The id of the prompt.
#         **kwargs: The variables to render the template with.
    Returns:
        str: The rendered prompt.
    
    """
    if prompt_id not in PROMPTS:
        raise ValueError(f"Prompt '{prompt_id}' not found")

    prompt = PROMPTS[prompt_id]
    return Template(prompt.template).safe_substitute(**kwargs)



def get_prompt(prompt_id: str) -> PromptsSpec:
    """Get the prompt by id.

    Args:
        prompt_id (str): The id of the prompt.

    Returns:
        PromptsSpec: The prompt object.
    """
    return PROMPTS[prompt_id]