"""
Call state management.
Uses in-memory storage for single-instance deployment.
Can be upgraded to Redis later for horizontal scaling.
"""
from __future__ import annotations
import json
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
from collections import OrderedDict
import asyncio

from app.config import settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class CallState:
    """State for an active call."""
    call_id: str
    direction: str = "outbound"
    status: str = "active"
    
    # Twilio identifiers
    twilio_call_sid: Optional[str] = None
    stream_sid: Optional[str] = None
    
    # Lead info
    to_number: Optional[str] = None
    from_number: Optional[str] = None
    customer_name: Optional[str] = None
    zip_code: Optional[str] = None
    
    # Conversation state
    goal: str = "rapport"
    slots: Dict[str, Any] = field(default_factory=dict)
    turns: List[Tuple[str, str]] = field(default_factory=list)
    
    # Flags
    introduced: bool = False
    identity_confirmed: bool = False
    dnc_requested: bool = False
    handoff_requested: bool = False
    
    # Timestamps
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    answered_at: Optional[float] = None
    ended_at: Optional[float] = None
    
    # Metrics
    turn_count: int = 0
    total_latency_ms: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CallState":
        if "turns" in data and data["turns"]:
            data["turns"] = [tuple(t) if isinstance(t, list) else t for t in data["turns"]]
        return cls(**data)
    
    def add_turn(self, role: str, text: str, max_turns: int = 50) -> None:
        """Add a conversation turn. Keep up to 50 turns (plenty for a call)."""
        self.turns.append((role, text))
        if len(self.turns) > max_turns:
            self.turns = self.turns[-max_turns:]
        self.turn_count += 1
        self.updated_at = time.time()
    
    def update_slots(self, updates: Dict[str, Any]) -> None:
        self.slots.update(updates)
        self.updated_at = time.time()
    
    @property
    def duration_sec(self) -> float:
        end = self.ended_at or time.time()
        start = self.answered_at or self.created_at
        return end - start
    
    @property
    def recent_turns(self) -> List[Tuple[str, str]]:
        """Get last 8 turns for quick reference."""
        return self.turns[-8:]
    
    @property
    def full_conversation(self) -> str:
        """Get full conversation as formatted string."""
        return "\n".join(f"{role.upper()}: {text}" for role, text in self.turns)
    
    @property
    def summary(self) -> str:
        parts = []
        if self.customer_name:
            parts.append(f"name={self.customer_name}")
        if self.identity_confirmed:
            parts.append("identity=confirmed")
        if self.slots.get("coverage_status"):
            parts.append(f"coverage={self.slots['coverage_status']}")
        if self.dnc_requested:
            parts.append("dnc=requested")
        return ", ".join(parts) if parts else "no_info"


class InMemoryStateStore:
    """
    Thread-safe in-memory state store.
    Suitable for single-instance deployments.
    
    Features:
    - LRU eviction to prevent memory bloat
    - TTL-based expiration
    - DNC list persistence (survives until restart)
    """
    
    def __init__(self, max_calls: int = 1000, ttl_seconds: int = 3600):
        self._states: OrderedDict[str, CallState] = OrderedDict()
        self._sid_map: Dict[str, str] = {}  # twilio_sid -> call_id
        self._dnc: set = set()
        self._max_calls = max_calls
        self._ttl = ttl_seconds
        self._lock = asyncio.Lock()
        
        logger.info(
            "In-memory state store initialized",
            max_calls=max_calls,
            ttl_seconds=ttl_seconds
        )
    
    async def connect(self) -> None:
        """No-op for in-memory store."""
        pass
    
    async def disconnect(self) -> None:
        """No-op for in-memory store."""
        pass
    
    async def _cleanup_expired(self) -> None:
        """Remove expired entries."""
        now = time.time()
        expired = [
            cid for cid, state in self._states.items()
            if now - state.updated_at > self._ttl
        ]
        for cid in expired:
            state = self._states.pop(cid, None)
            if state and state.twilio_call_sid:
                self._sid_map.pop(state.twilio_call_sid, None)
    
    async def _enforce_limit(self) -> None:
        """Remove oldest entries if over limit."""
        while len(self._states) > self._max_calls:
            cid, state = self._states.popitem(last=False)
            if state.twilio_call_sid:
                self._sid_map.pop(state.twilio_call_sid, None)
    
    async def get(self, call_id: str) -> Optional[CallState]:
        async with self._lock:
            state = self._states.get(call_id)
            if state:
                # Move to end (LRU)
                self._states.move_to_end(call_id)
            return state
    
    async def get_or_create(self, call_id: str, **defaults) -> CallState:
        async with self._lock:
            if call_id in self._states:
                self._states.move_to_end(call_id)
                return self._states[call_id]
            
            # Cleanup before adding
            await self._cleanup_expired()
            await self._enforce_limit()
            
            state = CallState(call_id=call_id, **defaults)
            self._states[call_id] = state
            return state
    
    async def save(self, state: CallState) -> None:
        async with self._lock:
            state.updated_at = time.time()
            self._states[state.call_id] = state
            self._states.move_to_end(state.call_id)
            
            if state.twilio_call_sid:
                self._sid_map[state.twilio_call_sid] = state.call_id
    
    async def get_by_twilio_sid(self, twilio_sid: str) -> Optional[CallState]:
        async with self._lock:
            call_id = self._sid_map.get(twilio_sid)
            if call_id and call_id in self._states:
                self._states.move_to_end(call_id)
                return self._states[call_id]
            return None
    
    async def delete(self, call_id: str) -> None:
        async with self._lock:
            state = self._states.pop(call_id, None)
            if state and state.twilio_call_sid:
                self._sid_map.pop(state.twilio_call_sid, None)
    
    async def list_active(self, limit: int = 100) -> List[str]:
        async with self._lock:
            return list(self._states.keys())[-limit:]
    
    async def add_to_dnc(self, phone_number: str) -> None:
        """Add phone to DNC list (persists until restart)."""
        self._dnc.add(phone_number)
        logger.info("Added to DNC", phone=phone_number)
    
    async def is_dnc(self, phone_number: str) -> bool:
        """Check if phone is on DNC list."""
        return phone_number in self._dnc
    
    def get_stats(self) -> Dict[str, Any]:
        """Get store statistics."""
        return {
            "active_calls": len(self._states),
            "dnc_count": len(self._dnc),
            "max_calls": self._max_calls,
        }


# Singleton instance
_store: Optional[InMemoryStateStore] = None


async def get_state_store() -> InMemoryStateStore:
    """Get the state store singleton."""
    global _store
    if _store is None:
        _store = InMemoryStateStore(
            max_calls=1000,
            ttl_seconds=settings.redis_call_ttl_sec  # Reuse config
        )
    return _store
