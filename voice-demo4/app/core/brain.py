"""
Fallback Conversation Brain (Template-based)

This is a simpler template-based brain that doesn't require LLM.
Used as a fallback when LLM is unavailable.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple
from enum import Enum
import re

from app.config import settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


class Stage(Enum):
    """Conversation stages."""
    OPENING = "opening"
    INTRO = "intro"
    DISCOVERY = "discovery"
    PITCH = "pitch"
    CONFIRMING = "confirming"
    TRANSFER = "transfer"
    CLOSING = "closing"


@dataclass
class ConversationState:
    """Full conversation state."""
    call_id: str
    customer_name: str = "there"
    customer_phone: str = ""
    
    # Stage tracking
    stage: Stage = Stage.OPENING
    
    # Conversation history
    messages: List[Dict[str, str]] = field(default_factory=list)
    turns: List[Tuple[str, str]] = field(default_factory=list)  # Legacy support
    
    # Facts learned
    identity_confirmed: bool = False
    has_insurance: Optional[bool] = None
    pitch_question_asked: bool = False
    
    # Outcomes
    ready_for_transfer: bool = False
    end_call: bool = False
    dnc_requested: bool = False
    transfer_number: str = ""
    end_reason: str = ""
    
    # Counters
    turn_count: int = 0
    not_interested_count: int = 0
    
    def add_message(self, role: str, content: str):
        """Add message to conversation history."""
        self.messages.append({"role": role, "content": content})
        self.turns.append((role, content))
        if role == "user":
            self.turn_count += 1
    
    def get_full_transcript(self) -> str:
        """Get full conversation for context."""
        lines = []
        for msg in self.messages:
            speaker = "Sarah" if msg["role"] == "assistant" else "Customer"
            lines.append(f"{speaker}: {msg['content']}")
        return "\n".join(lines)


class ConversationBrain:
    """
    Template-based conversation brain.
    
    This is a fallback when LLM is unavailable.
    Uses simple pattern matching for intent detection.
    """
    
    def __init__(self, llm_client=None, transfer_number: str = None):
        self.transfer_number = transfer_number or getattr(settings, 'transfer_number', '')
        logger.info("Template brain initialized (LLM fallback)")
    
    async def get_opening(self, state: ConversationState) -> Tuple[str, str]:
        """Opening greeting."""
        if state.customer_name and state.customer_name != "there":
            opening = f"Hello, is this {state.customer_name}?"
        else:
            opening = "Hello?"
        
        state.add_message("assistant", opening)
        state.stage = Stage.OPENING
        
        return opening, "neutral"
    
    async def process_turn(
        self, 
        state: ConversationState, 
        user_text: str
    ) -> Tuple[str, str, ConversationState]:
        """Process user input with template matching."""
        
        user_text = user_text.strip()
        state.add_message("user", user_text)
        user_lower = user_text.lower()
        
        # DNC request
        if self._is_dnc_request(user_lower):
            return self._end_call(state, "No problem, I've removed your number. Take care.", "dnc")
        
        # Hostile
        if self._is_hostile(user_lower):
            return self._end_call(state, "Sorry to bother you. Take care.", "hostile")
        
        # Handle by stage
        if state.stage == Stage.OPENING:
            if self._identity_confirmed(user_lower):
                state.identity_confirmed = True
                state.stage = Stage.INTRO
                response = f"Hey {state.customer_name}, I'm Sarah from Endeavor Health Services. Quick question - do you have health insurance right now?"
                state.add_message("assistant", response)
                return response, "neutral", state
            elif self._wrong_person(user_lower):
                return self._end_call(state, "Oh sorry, wrong number! Have a good one.", "wrong_person")
            else:
                response = f"Sorry, is this {state.customer_name}?"
                state.add_message("assistant", response)
                return response, "neutral", state
        
        elif state.stage == Stage.INTRO:
            if self._says_no_insurance(user_lower):
                state.has_insurance = False
                state.stage = Stage.CONFIRMING
                state.pitch_question_asked = True
                response = "Got it. You might qualify for free coverage through government subsidies. Want me to check real quick? Takes 2 minutes."
                state.add_message("assistant", response)
                return response, "convincing", state
            elif self._says_has_insurance(user_lower):
                state.has_insurance = True
                state.stage = Stage.DISCOVERY
                response = "Good you're covered. When's the last time you reviewed it? Lot of people overpaying these days."
                state.add_message("assistant", response)
                return response, "neutral", state
            else:
                response = "Do you have health insurance right now?"
                state.add_message("assistant", response)
                return response, "neutral", state
        
        elif state.stage == Stage.DISCOVERY:
            if self._user_confirms_check(user_lower):
                state.stage = Stage.CONFIRMING
                state.pitch_question_asked = True
                response = "Yeah, could be worth a look. Want me to check if you qualify for any savings? Takes 2 minutes, totally free."
                state.add_message("assistant", response)
                return response, "convincing", state
            elif self._user_declines(user_lower):
                state.not_interested_count += 1
                if state.not_interested_count >= 2:
                    return self._end_call(state, "No problem, take care!", "not_interested")
                response = "No worries. Just wanted to make sure you're not missing out. Take care!"
                state.add_message("assistant", response)
                state.end_call = True
                return response, "calm", state
            else:
                response = "Want me to check if you could save on your insurance?"
                state.add_message("assistant", response)
                return response, "neutral", state
        
        elif state.stage == Stage.CONFIRMING:
            if self._user_confirms_check(user_lower):
                return self._do_transfer(state)
            elif self._user_declines(user_lower):
                state.not_interested_count += 1
                if state.not_interested_count >= 2:
                    return self._end_call(state, "No problem at all. Take care!", "not_interested")
                response = "No worries. Just wanted to make sure you're not missing out. You sure?"
                state.add_message("assistant", response)
                return response, "calm", state
            else:
                response = "So would you like me to check your eligibility? It's free and takes 2 minutes."
                state.add_message("assistant", response)
                return response, "convincing", state
        
        # Fallback
        response = "Sorry, could you say that again?"
        state.add_message("assistant", response)
        return response, "neutral", state
    
    # Detection methods
    def _identity_confirmed(self, text: str) -> bool:
        patterns = [r'^(yes|yeah|yep|yup|speaking|correct|this is|that\'?s me)']
        return any(re.search(p, text) for p in patterns)
    
    def _wrong_person(self, text: str) -> bool:
        patterns = [r'wrong (number|person)', r'(not|isn\'?t)\s*(me|him|her)']
        return any(re.search(p, text) for p in patterns)
    
    def _says_has_insurance(self, text: str) -> bool:
        if any(neg in text for neg in ["don't", "dont", "no ", "not "]):
            return False
        patterns = [r'(i|we|yeah i) (have|got|do have)', r'^(yes|yeah|yep|i do)\b']
        return any(re.search(p, text) for p in patterns)
    
    def _says_no_insurance(self, text: str) -> bool:
        patterns = [r'(don\'?t|do not|dont) have', r'^(no|nope|nah)\b', r'no.*(insurance|coverage)']
        return any(re.search(p, text) for p in patterns)
    
    def _user_confirms_check(self, text: str) -> bool:
        patterns = [r'^(yes|yeah|yep|sure|okay|ok|yup)', r'^(go ahead|please|alright|fine)']
        return any(re.search(p, text) for p in patterns)
    
    def _user_declines(self, text: str) -> bool:
        patterns = [r'(not|no) (interested|thanks)', r'^(no|nope|nah)', r'(don\'?t|dont) (want|need)']
        return any(re.search(p, text) for p in patterns)
    
    def _is_dnc_request(self, text: str) -> bool:
        patterns = [r'(remove|take).*(me|number|off)', r'(don\'?t|stop|never) call', r'do not call']
        return any(re.search(p, text) for p in patterns)
    
    def _is_hostile(self, text: str) -> bool:
        if '?' in text:
            return False
        return bool(re.search(r'(fuck you|fuck off|go to hell)', text))
    
    def _do_transfer(self, state: ConversationState) -> Tuple[str, str, ConversationState]:
        """Execute transfer."""
        state.ready_for_transfer = True
        state.transfer_number = self.transfer_number
        state.stage = Stage.TRANSFER
        response = "Great, connecting you now to verify your eligibility. One moment."
        state.add_message("assistant", response)
        return response, "convincing", state
    
    def _end_call(self, state: ConversationState, message: str, reason: str) -> Tuple[str, str, ConversationState]:
        """End the call."""
        state.end_call = True
        state.end_reason = reason
        state.stage = Stage.CLOSING
        if reason == "dnc":
            state.dnc_requested = True
        state.add_message("assistant", message)
        return message, "calm", state
    
    def should_transfer(self, state: ConversationState) -> bool:
        return state.ready_for_transfer and bool(self.transfer_number)
    
    def should_end_call(self, state: ConversationState) -> bool:
        return state.end_call or state.dnc_requested
    
    def get_transfer_number(self, state: ConversationState) -> str:
        return state.transfer_number or self.transfer_number


def get_brain(llm_client=None) -> ConversationBrain:
    """Factory function."""
    return ConversationBrain(llm_client=llm_client)
