"""
AWS Secrets Manager Integration

Fetches and caches secrets for:
- Database credentials
- Twilio credentials
- Other sensitive config
"""

import json
import os
from typing import Dict, Any, Optional
from functools import lru_cache

import boto3
from botocore.exceptions import ClientError

from app.utils.logging import get_logger

logger = get_logger(__name__)

# Cache for secrets (avoid repeated API calls)
_secrets_cache: Dict[str, Any] = {}


def get_secret(secret_name: str = None, region_name: str = None) -> Dict[str, Any]:
    """
    Fetch secret from AWS Secrets Manager.
    
    Args:
        secret_name: Name of the secret (default: voice_agent)
        region_name: AWS region (default: us-east-1)
    
    Returns:
        Parsed secret as dictionary
    """
    secret_name = secret_name or os.getenv("AWS_SECRET_NAME", "voice_agent")
    region_name = region_name or os.getenv("AWS_REGION", "us-east-1")
    
    # Check cache first
    cache_key = f"{region_name}/{secret_name}"
    if cache_key in _secrets_cache:
        return _secrets_cache[cache_key]
    
    logger.info(f"Fetching secret from AWS Secrets Manager: {secret_name}")
    
    try:
        # Create Secrets Manager client
        session = boto3.session.Session()
        client = session.client(
            service_name='secretsmanager',
            region_name=region_name
        )
        
        # Fetch secret
        response = client.get_secret_value(SecretId=secret_name)
        secret_string = response['SecretString']
        
        # Parse JSON
        secret_data = json.loads(secret_string)
        
        # Cache it
        _secrets_cache[cache_key] = secret_data
        
        logger.info(f"Secret loaded successfully: {secret_name}")
        return secret_data
        
    except ClientError as e:
        error_code = e.response.get('Error', {}).get('Code', 'Unknown')
        logger.error(f"Failed to fetch secret: {error_code} - {e}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse secret JSON: {e}")
        raise


def get_database_config() -> Dict[str, Any]:
    """Get database configuration from secrets."""
    secrets = get_secret()
    db_config = secrets.get("database", {})
    
    return {
        "host": db_config.get("host", "localhost"),
        "port": int(db_config.get("port", 1433)),
        "user": db_config.get("user", ""),
        "password": db_config.get("password", ""),
        "database": db_config.get("database", "master"),
    }


def get_twilio_config() -> Dict[str, Any]:
    """Get Twilio configuration from secrets."""
    secrets = get_secret()
    twilio_config = secrets.get("twilio", {})
    
    return {
        "account_sid": twilio_config.get("TWILIO_ACCOUNT_SID", ""),
        "auth_token": twilio_config.get("TWILIO_AUTH_TOKEN", ""),
        "from_number": twilio_config.get("TWILIO_FROM_NUMBER", ""),
    }


def get_transfer_number() -> str:
    """Get transfer number from secrets."""
    secrets = get_secret()
    return secrets.get("transfer_number", secrets.get("TRANSFER_NUMBER", ""))


def get_llm_config() -> Dict[str, Any]:
    """Get LLM configuration from secrets (optional)."""
    secrets = get_secret()
    llm_config = secrets.get("llm", {})
    
    return {
        "url": llm_config.get("url", os.getenv("LLM_URL", "http://ollama:11434/api/generate")),
        "model": llm_config.get("model", os.getenv("LLM_MODEL", "llama3.1:8b-instruct-q4_K_M")),
    }


# For environments without AWS (local development)
def get_secret_local() -> Dict[str, Any]:
    """
    Fallback for local development - read from environment variables.
    """
    return {
        "database": {
            "host": os.getenv("DB_HOST", "localhost"),
            "port": os.getenv("DB_PORT", "1433"),
            "user": os.getenv("DB_USER", ""),
            "password": os.getenv("DB_PASSWORD", ""),
            "database": os.getenv("DB_NAME", "master"),
        },
        "twilio": {
            "TWILIO_ACCOUNT_SID": os.getenv("TWILIO_ACCOUNT_SID", ""),
            "TWILIO_AUTH_TOKEN": os.getenv("TWILIO_AUTH_TOKEN", ""),
            "TWILIO_FROM_NUMBER": os.getenv("TWILIO_FROM_NUMBER", ""),
        },
        "transfer_number": os.getenv("TRANSFER_NUMBER", ""),
        "llm": {
            "url": os.getenv("LLM_URL", "http://ollama:11434/api/generate"),
            "model": os.getenv("LLM_MODEL", "llama3.1:8b-instruct-q4_K_M"),
        }
    }


def init_secrets(use_aws: bool = None) -> Dict[str, Any]:
    """
    Initialize secrets from AWS or local environment.
    
    Args:
        use_aws: Force AWS (True) or local (False). 
                 If None, auto-detect based on AWS_SECRET_NAME env var.
    
    Returns:
        Secret dictionary
    """
    if use_aws is None:
        use_aws = bool(os.getenv("AWS_SECRET_NAME"))
    
    if use_aws:
        try:
            return get_secret()
        except Exception as e:
            logger.warning(f"AWS Secrets Manager failed, falling back to env vars: {e}")
            return get_secret_local()
    else:
        logger.info("Using local environment variables for secrets")
        return get_secret_local()


# Pre-load on import if AWS is configured
if os.getenv("AWS_SECRET_NAME"):
    try:
        init_secrets(use_aws=True)
    except Exception as e:
        logger.warning(f"Failed to pre-load secrets: {e}")
