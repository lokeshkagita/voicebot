"""
Prompt Loader

Loads system prompts from local JSON file at application startup.

Usage:
    from app.utils.prompts import get_system_prompt, init_prompts
    
    # At startup
    await init_prompts()
    
    # Get prompt
    prompt = get_system_prompt()
"""

import json
import os
from pathlib import Path
from typing import Optional

from app.utils.logging import get_logger

logger = get_logger(__name__)

# Cached prompt
_system_prompt: Optional[str] = None
_prompt_loaded: bool = False

# Path to local prompt file
PROMPTS_DIR = Path(__file__).parent.parent.parent / "prompts"
DEFAULT_PROMPT_FILE = "system_prompt.json"


def load_prompt_from_file(file_path: str = None) -> Optional[str]:
    """
    Load system prompt from local JSON file.
    
    Args:
        file_path: Path to prompt file (default: prompts/system_prompt.json)
    
    Returns:
        System prompt string, or None if failed
    
    Expected file format (JSON):
        {
            "SYSTEM_PROMPT": "You are Sarah..."
        }
    
    Or plain text (.txt):
        You are Sarah...
    """
    try:
        if file_path:
            prompt_path = Path(file_path)
        else:
            prompt_path = PROMPTS_DIR / DEFAULT_PROMPT_FILE
        
        if not prompt_path.exists():
            logger.warning(f"Prompt file not found: {prompt_path}")
            return None
        
        logger.info(f"Loading prompt from: {prompt_path}")
        
        content = prompt_path.read_text(encoding='utf-8')
        
        # Check if JSON or plain text
        if prompt_path.suffix == '.json':
            data = json.loads(content)
            prompt = data.get('SYSTEM_PROMPT')
            if not prompt:
                logger.error("JSON file missing 'SYSTEM_PROMPT' key")
                return None
            logger.info(f"Loaded prompt from JSON: {len(prompt)} chars")
            return prompt
        else:
            # Plain text file
            logger.info(f"Loaded prompt from text: {len(content)} chars")
            return content.strip()
        
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse prompt JSON: {e}")
        return None
    except Exception as e:
        logger.error(f"Failed to load prompt from file: {e}")
        return None


async def init_prompts(
    bucket: str = None, 
    key: str = None, 
    region: str = None
) -> str:
    """
    Initialize system prompt at application startup.
    
    Loads from local JSON file.
    
    Args:
        bucket: Ignored (kept for backward compatibility)
        key: Ignored (kept for backward compatibility)
        region: Ignored (kept for backward compatibility)
    
    Returns:
        The loaded system prompt
    """
    global _system_prompt, _prompt_loaded
    
    # Try loading from local file
    prompt = load_prompt_from_file()
    
    if prompt:
        _system_prompt = prompt
        _prompt_loaded = True
        logger.info("System prompt loaded from local file")
        return prompt
    
    # This shouldn't happen if the prompt file exists
    raise RuntimeError("Failed to load system prompt - check prompts/system_prompt.json")


def get_system_prompt() -> str:
    """
    Get the system prompt (cached).
    
    If not initialized, attempts to load from file.
    
    Returns:
        System prompt string
    """
    global _system_prompt, _prompt_loaded
    
    if not _prompt_loaded or _system_prompt is None:
        logger.warning("Prompt not initialized, loading from file...")
        prompt = load_prompt_from_file()
        if prompt:
            _system_prompt = prompt
            _prompt_loaded = True
        else:
            raise RuntimeError("System prompt not available")
    
    return _system_prompt


def reload_prompt() -> str:
    """
    Force reload prompt from file (useful for hot-reloading).
    
    Returns:
        The reloaded system prompt
    """
    global _prompt_loaded
    _prompt_loaded = False
    
    import asyncio
    return asyncio.get_event_loop().run_until_complete(init_prompts())


# Sync version for non-async contexts
def init_prompts_sync() -> str:
    """Synchronous version of init_prompts."""
    global _system_prompt, _prompt_loaded
    
    prompt = load_prompt_from_file()
    
    if prompt:
        _system_prompt = prompt
        _prompt_loaded = True
        logger.info("System prompt loaded from local file (sync)")
        return prompt
    
    raise RuntimeError("Failed to load system prompt")
