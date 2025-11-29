from litellm import completion
import os
import json
import time

# Get the model name from environment variable, default to Groq
LLM_MODEL = os.environ.get("LLM_MODEL", "groq/llama-3.1-8b-instant")

def get_response_from_llm(prompt):
    """
    Calls the LLM and returns the response.

    Args:
        prompt (str): The string to prompt the LLM with.

    Returns:
        str: The response from the LLM.
    """
    
    # Get Groq API key
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set")
    
    try:
        response = completion(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            api_key=api_key
        )
    except Exception as e:
        if "rate limit" in str(e).lower():
            raise ValueError(f"Rate limit exceeded for {LLM_MODEL}. Please wait a few minutes and try again.")
        elif "quota" in str(e).lower() or "credit" in str(e).lower():
            raise ValueError(f"API quota/credits exceeded for {LLM_MODEL}. Please check your account balance.")
        else:
            raise e
    
    # Add a small delay to avoid hitting rate limits
    time.sleep(0.5)
    
    return response.choices[0].message.content


def parse_json_response(response):
    # Parse the JSON response
    try:
        response = response.strip("```json")
        response = response.strip("```")
        return json.loads(response)
    except json.JSONDecodeError:
        return None