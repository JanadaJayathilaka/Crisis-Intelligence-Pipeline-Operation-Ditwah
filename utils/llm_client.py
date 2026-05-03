
from typing import Literal, Optional
from dotenv import load_dotenv
import os

from groq import Groq
from google import genai
import groq
from openai import OpenAI

#load environment variables from .env file
load_dotenv()

class LLMClient:
    def __init__(
        self,
        provider: Literal["openai", "google", "groq"],
        model: str,
        max_retries: Optional[int] = None,
        hard_prompt_cap: Optional[int] = None,
    ): 
        self.provider = provider
        self.model = model
        self.max_retries = max_retries or int(os.getenv("LLM_MAX_RETRIES", 3))
        self.hard_prompt_cap = hard_prompt_cap or int(os.getenv("LLM_HARD_PROMPT_CAP", 2048))

    def _init_client(self) -> None:
        """Initialize provider-specific client."""
        if self.provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment")
            self.client = OpenAI(
                                api_key=api_key
                                )

        elif self.provider == "google":
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY not found in environment")
            self.client = genai.Client(api_key=api_key)

        elif self.provider == "groq":
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY not found in environment")
            self.client = Groq(
                               api_key=api_key
                               )
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[list[str]] = None,
    ) -> str:
        """Send a chat completion request to the LLM provider."""
        if not hasattr(self, "client"):
            self._init_client()

        if self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stop=stop
            )
            return response.choices[0].message.content

        elif self.provider == "google":
            response = self.client.models.generate_content(
                model=self.model,
                contents=messages,
                generation_config={
                    "temperature": temperature,
                    "max_output_tokens": max_tokens,
                    "stop_sequences": stop
                }
            )
            return response.text

        elif self.provider == "groq":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stop=stop
            )
            return response.choices[0].message.content
    
