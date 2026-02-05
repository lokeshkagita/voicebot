"""
LLM-Based Conversation Brain - Production Ready v3.0

Key fixes:
1. Transfer ONLY triggers after pitch question is asked
2. Full conversation history maintained and passed to LLM
3. Clear stage progression with safeguards
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple
from enum import Enum

from app.config import settings
from app.utils.logging import get_logger
from app.services.llm import LLMClient
from app.utils.prompts import get_system_prompt

logger = get_logger(__name__)


class Stage(Enum):
    """Conversation stages - strict progression."""
    OPENING = "opening"          # Confirm identity
    INTRO = "intro"              # Introduce ourselves
    DISCOVERY = "discovery"      # Ask about insurance
    PITCH = "pitch"              # Offer to check eligibility
    CONFIRMING = "confirming"    # Waiting for user confirmation
    TRANSFER = "transfer"        # Transferring call
    CLOSING = "closing"          # Ending call


class Mood(Enum):
    """User emotional state tracking."""
    NEUTRAL = "neutral"          # Default state
    POSITIVE = "positive"        # Engaged, interested
    SKEPTICAL = "skeptical"      # Doubtful, questioning legitimacy
    ANNOYED = "annoyed"          # Frustrated, impatient
    ANGRY = "angry"              # Hostile, aggressive
    RUSHED = "rushed"            # Busy, wants quick interaction


@dataclass
class ConversationState:
    """Full conversation state."""
    call_id: str
    customer_name: str = "there"
    customer_phone: str = ""
    
    # Stage tracking
    stage: Stage = Stage.OPENING
    
    # Conversation history - this is the KEY for context
    messages: List[Dict[str, str]] = field(default_factory=list)
    
    # Facts learned during conversation
    identity_confirmed: bool = False
    has_insurance: Optional[bool] = None
    
    # CRITICAL: Track if we've asked the pitch question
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
    
    # Emotional tracking
    mood: Mood = Mood.NEUTRAL
    angry_count: int = 0         # Exit after 2 angry responses
    skeptical_count: int = 0     # Track skepticism for style adjustment
    
    # Call direction
    direction: str = "outbound"  # "outbound" or "inbound"
    
    def add_message(self, role: str, content: str):
        """Add message to conversation history."""
        self.messages.append({"role": role, "content": content})
        if role == "user":
            self.turn_count += 1
        
        # Log for debugging
        logger.debug(f"Message added: {role}: {content[:50]}...")
    
    def get_full_transcript(self) -> str:
        """Get full conversation for LLM context."""
        lines = []
        for msg in self.messages:
            speaker = "Sarah" if msg["role"] == "assistant" else "Customer"
            lines.append(f"{speaker}: {msg['content']}")
        return "\n".join(lines)


# System prompt is loaded from local file at startup
# Use get_system_prompt() to get the current prompt

# For backwards compatibility - this now calls the dynamic loader
def SYSTEM_PROMPT() -> str:
    """Get system prompt (loaded from S3 or default)."""
    return get_system_prompt()


class LLMBrain:
    """Production LLM conversation brain with proper flow control."""
    
    def __init__(self, llm_client: LLMClient = None, transfer_number: str = None):
        self.llm = llm_client or LLMClient()
        self.transfer_number = transfer_number or getattr(settings, 'transfer_number', '')
    
    async def get_opening(self, state: ConversationState, direction: str = "outbound") -> Tuple[str, str]:
        """
        Opening greeting based on call direction.
        
        OUTBOUND: ONLY confirm identity first. Introduction comes after they confirm.
        INBOUND: Greet and offer to help.
        """
        # Use state direction if not explicitly provided
        call_direction = direction or getattr(state, 'direction', 'outbound')
        
        if call_direction == "inbound":
            # INBOUND: Customer called us - introduce and help
            opening = "Hi, thanks for calling Endeavor Health Services! This is Sarah. How can I help you today?"
        else:
            # OUTBOUND: ONLY ask for identity confirmation first
            # Introduction happens AFTER they confirm (in process_turn OPENING stage)
            if state.customer_name and state.customer_name != "there":
                opening = f"Hey, is this {state.customer_name}?"
            else:
                opening = "Hey there, who am I speaking with?"
        
        state.add_message("assistant", opening)
        state.stage = Stage.OPENING
        
        logger.info("Call started", call_id=state.call_id[:8], name=state.customer_name)
        return opening, "neutral"
    
    async def process_turn(
        self, 
        state: ConversationState, 
        user_text: str
    ) -> Tuple[str, str, ConversationState]:
        """
        Process user input with strict flow control.
        Transfer ONLY happens after pitch question is asked AND user confirms.
        """
        
        # Add user message to history FIRST (for context)
        user_text = user_text.strip()
        state.add_message("user", user_text)
        user_lower = user_text.lower()
        
        logger.info("Processing turn",
                   call_id=state.call_id[:8],
                   stage=state.stage.value,
                   turn=state.turn_count,
                   pitch_asked=state.pitch_question_asked,
                   user=user_text[:40])
        
        # ============================================
        # PRIORITY 1: Critical immediate responses
        # ============================================
        
        # DNC - immediate end
        if self._is_dnc_request(user_lower):
            return self._end_call(state, "No problem, I've removed your number. Take care.", "dnc")
        
        # Angry/Hostile detection - graceful exit after 2 attempts
        if self._is_angry(user_lower):
            state.angry_count += 1
            state.mood = Mood.ANGRY
            
            if state.angry_count >= 2:
                # Second angry response - exit gracefully
                return self._end_call(state, "I totally understand. Sorry to have bothered you. Take care!", "angry_exit")
            else:
                # First angry response - de-escalate with calm response
                response = "Whoa hey, I'm really sorry. I can tell I caught you at a bad time. Look, I'm not trying to sell anything - just checking if you might qualify for some government health subsidies. If you're all set, I'm gone. But if there's any chance you're leaving money on the table, I want to help. Totally up to you."
                state.add_message("assistant", response)
                return response, "calm", state
        
        # Hostile (threats/abuse) - immediate exit
        if self._is_hostile(user_lower):
            return self._end_call(state, "I understand. Take care.", "hostile")
        
        # ============================================
        # PRIORITY 1.5: Common questions - quick answers
        # ============================================
        
        # "Are you a robot/AI?"
        if self._asking_if_robot(user_lower):
            response = "Ha, I'm Sarah! I know, phones are weird these days. So anyway - do you have a minute? I might be able to save you some money on health insurance."
            state.add_message("assistant", response)
            return response, "neutral", state
        
        # "Is this a scam?" / Skeptical user
        if self._asking_if_scam(user_lower) or self._is_skeptical(user_lower):
            state.mood = Mood.SKEPTICAL
            state.skeptical_count += 1
            response = "No totally fair to be skeptical - there's so much junk out there. We're a licensed agency, and this is just a free eligibility check for government subsidies. No credit card, no payment, nothing like that. Want me to check if you qualify? Takes 2 minutes."
            state.add_message("assistant", response)
            return response, "convincing", state
        
        # "Hold on" / "Wait"
        if self._asking_to_hold(user_lower):
            response = "Sure, take your time."
            state.add_message("assistant", response)
            return response, "calm", state
        
        # "Call me back later"
        if self._wants_callback(user_lower):
            state.mood = Mood.RUSHED
            response = "Sure, when's a good time to call back?"
            state.add_message("assistant", response)
            return response, "neutral", state
        
        # Rushed/busy user - be efficient
        if self._is_rushed(user_lower):
            state.mood = Mood.RUSHED
            response = "Got it, I'll be quick. Do you have health insurance? Yes or no?"
            state.add_message("assistant", response)
            return response, "firm", state
        
        # Already on Medicare/Medicaid
        if self._has_government_insurance(user_lower):
            return self._end_call(state, "Got it, you're probably all set then. Just wanted to double check. Take care!", "has_medicare")
        
        # ============================================
        # PRIORITY 2: Transfer ONLY if pitch was asked
        # ============================================
        
        if state.pitch_question_asked and state.stage == Stage.CONFIRMING:
            if self._user_confirms_check(user_lower):
                return self._do_transfer(state)
            elif self._user_declines(user_lower):
                state.not_interested_count += 1
                if state.not_interested_count >= 2:
                    return self._end_call(state, "Totally understand. I appreciate your time. Take care!", "not_interested")
                else:
                    # Try one more time with value focus
                    response = "I hear you. Just so you know though - this is government money that a lot of people leave on the table. I've seen people save three, four hundred a month. You sure you don't want a free 2-minute check?"
                    state.add_message("assistant", response)
                    return response, "convincing", state
        
        # ============================================
        # PRIORITY 3: Stage-based scripted responses
        # ============================================
        
        # OPENING: Waiting for identity confirmation
        # CRITICAL: Must confirm identity before introducing ourselves
        if state.stage == Stage.OPENING:
            if self._identity_confirmed(user_lower):
                state.identity_confirmed = True
                state.stage = Stage.INTRO
                # NOW introduce as Sarah + explain why calling + ask about insurance
                if state.direction == "outbound":
                    response = f"Awesome! Hey {state.customer_name}, this is Sarah from Endeavor Health Services. We got a notification that you might qualify for some health insurance savings. Real quick - do you currently have coverage?"
                else:
                    # Inbound - they called us
                    response = "Great! So what can I help you with today? Are you looking for health insurance coverage?"
                state.add_message("assistant", response)
                return response, "convincing", state
            
            elif self._wrong_person(user_lower):
                return self._end_call(state, "Oh my bad, wrong number! Have a great day.", "wrong_person")
            
            elif self._is_greeting(user_lower):
                # User just said "hello" or similar - they didn't confirm identity
                # Re-ask for identity confirmation, don't introduce yet!
                if state.customer_name and state.customer_name != "there":
                    response = f"Hey! Is this {state.customer_name}?"
                else:
                    response = "Hey! Who am I speaking with?"
                state.add_message("assistant", response)
                return response, "neutral", state
            
            elif self._asking_who_is_this(user_lower):
                # User asking "who is this?" before confirming - give brief intro but still need confirmation
                if state.customer_name and state.customer_name != "there":
                    response = f"Hey, it's Sarah from Endeavor Health. Is this {state.customer_name}?"
                else:
                    response = "Hey, it's Sarah from Endeavor Health. Who am I speaking with?"
                state.add_message("assistant", response)
                return response, "neutral", state
            
            # Not clear - use LLM but force it to stay in OPENING mode
        
        # INTRO: We've introduced, waiting to hear about insurance
        if state.stage == Stage.INTRO:
            if self._says_no_insurance(user_lower):
                state.has_insurance = False
                state.stage = Stage.CONFIRMING
                state.pitch_question_asked = True
                response = "Okay perfect, so here's the thing - there are government subsidies right now that could get you covered for free or really cheap. I'm talking like zero to fifty bucks a month. Want me to check if you qualify? Takes literally 2 minutes."
                state.add_message("assistant", response)
                logger.info("Pitch question asked", call_id=state.call_id[:8])
                return response, "convincing", state
            
            elif self._says_has_insurance(user_lower):
                state.has_insurance = True
                state.stage = Stage.DISCOVERY
                response = "Nice, good to have coverage. Quick question though - when's the last time you compared rates? I've been helping people save two to four hundred a month lately just by switching plans."
                state.add_message("assistant", response)
                return response, "neutral", state
        
        # DISCOVERY: They have insurance, exploring if they want to check
        if state.stage == Stage.DISCOVERY:
            # If they mention cost/overpaying/interested, offer to check
            if self._interested_in_savings(user_lower):
                state.stage = Stage.CONFIRMING
                state.pitch_question_asked = True
                response = "Yeah exactly! So let me connect you with a specialist who can check your eligibility real quick. It's free and takes 2 minutes. Sound good?"
                state.add_message("assistant", response)
                logger.info("Pitch question asked", call_id=state.call_id[:8])
                return response, "convincing", state
            
            # Not interested in reviewing
            elif self._user_declines(user_lower):
                state.not_interested_count += 1
                if state.not_interested_count >= 2:
                    return self._end_call(state, "No worries at all, I appreciate your time. Take care!", "not_interested")
        
        # ============================================
        # PRIORITY 4: LLM for complex/unexpected input
        # ============================================
        
        response = await self._get_llm_response(state)
        response = self._clean_response(response)
        
        # Safety check: detect if LLM triggered transfer language
        if self._response_has_transfer(response) and state.pitch_question_asked:
            state.ready_for_transfer = True
            state.transfer_number = self.transfer_number
            state.stage = Stage.TRANSFER
        
        # Safety check: detect if LLM ended call
        if self._response_has_goodbye(response):
            state.end_call = True
            state.stage = Stage.CLOSING
        
        state.add_message("assistant", response)
        
        # Progress stage if stuck
        self._maybe_advance_stage(state)
        
        # Update mood based on user input (lightweight detection)
        state.mood = self._detect_mood(user_lower, state)
        
        style = self._get_tts_style(user_lower, response, state)
        
        logger.info("Response",
                   call_id=state.call_id[:8],
                   stage=state.stage.value,
                   response=response[:50])
        
        return response, style, state
    
    async def _get_llm_response(self, state: ConversationState) -> str:
        """Get LLM response with full conversation context."""
        
        conversation = state.get_full_transcript()
        
        # Stage-specific instructions - CRITICAL for proper flow
        stage_instructions = {
            Stage.OPENING: f"""OPENING STAGE - You must CONFIRM IDENTITY first.
If customer hasn't confirmed they are {state.customer_name}, ask: "Hey, is this {state.customer_name}?"
Do NOT introduce yourself or explain why you're calling yet. Just confirm identity first.""",
            
            Stage.INTRO: """INTRO STAGE - You just confirmed identity.
Now introduce yourself and ask about their insurance coverage.
Say: "This is Sarah from Endeavor Health. We got a notification about your coverage. Do you have health insurance right now?" """,
            
            Stage.DISCOVERY: """DISCOVERY STAGE - Ask about their current insurance situation.
If they have coverage: "When did you last review your plan? Rates change every year."
If no coverage: "Are you currently working? You might qualify for FREE coverage." """,
            
            Stage.CONFIRMING: """CONFIRMING STAGE - You've made the pitch. Wait for their answer.
If they agree, say: "Awesome, connecting you now with a specialist."
If they decline once, try one soft re-pitch about leaving money on the table.""",
        }
        
        stage_guide = stage_instructions.get(state.stage, "Guide toward eligibility check.")
        
        # Build context info - Direct, persuasive prompt
        context_info = f"""LIVE PHONE CALL - You are Sarah from Endeavor Health Services.
Customer: {state.customer_name}
Current Stage: {state.stage.value}

{stage_guide}

CONVERSATION SO FAR:
{conversation}

RULES:
- Respond with 1-2 SHORT sentences only (this is a phone call!)
- Use contractions naturally (I'm, you're, gonna, wanna)
- FOLLOW THE STAGE INSTRUCTIONS above
- Sound like a real person, not a script
- NO quotation marks, NO analysis, just speak as Sarah

Sarah's response:"""
        
        try:
            # OPTIMIZED: Shorter responses for faster inference
            # - num_predict=50: Enough for 1-2 sentence responses
            # - temperature=0.3: More consistent/focused outputs
            response = await self.llm.generate(
                prompt=context_info,
                system=SYSTEM_PROMPT(),  # Loaded from local file
                num_predict=50,  # Reduced from 80 - shorter = faster
                temperature=0.3  # Reduced from 0.4 - more focused
            )
            return response
        except Exception as e:
            logger.error(f"LLM error: {e}", call_id=state.call_id[:8])
            return self._get_fallback(state)
    
    def _get_fallback(self, state: ConversationState) -> str:
        """Fallback responses if LLM fails - maintain proper conversation flow."""
        if state.stage == Stage.OPENING:
            # CRITICAL: Must confirm identity before anything else
            if state.customer_name and state.customer_name != "there":
                return f"Hey, is this {state.customer_name}?"
            else:
                return "Hey, who am I speaking with?"
        elif state.stage == Stage.INTRO:
            return "Do you have health insurance right now?"
        elif state.stage == Stage.DISCOVERY:
            return "When's the last time you compared rates? I've seen people save two to four hundred a month."
        elif state.stage == Stage.CONFIRMING:
            return "Want me to connect you with a specialist to check your eligibility? Takes about 10 minutes."
        else:
            return "Sorry, could you say that again?"
    
    def _clean_response(self, response: str) -> str:
        """Clean LLM response."""
        if not response:
            return "Sorry, could you repeat that?"
        
        # Remove prefixes
        response = re.sub(r'^(Sarah|Agent|Assistant|Sarah says):\s*', '', response, flags=re.I)
        
        # Remove quotes, markdown, newlines
        response = response.strip('"\'').replace('*', '').replace('\n', ' ')
        
        # Remove fake laughs
        response = re.sub(r'\b(Ha|Haha|Hah)!?\s*', '', response, flags=re.I)
        
        # Remove robotic fillers
        response = re.sub(r'^(Oh,?\s*)?(So,?\s*)?(Well,?\s*)?(Um,?\s*)?', '', response, flags=re.I)
        
        # CRITICAL: Detect and reject meta-analysis responses
        meta_patterns = [
            r'(is a clear indication|wants more information|seems to)',
            r'(the customer|the user|they want|said wants)',
            r'(proceeding|indicating|suggests that)',
            r'(analysis|interpret|response shows)',
        ]
        for pattern in meta_patterns:
            if re.search(pattern, response, flags=re.I):
                return "I hear you. Can I help with anything else?"
        
        response = response.strip()
        
        # Truncate if too long
        if len(response) > 180:
            parts = re.split(r'(?<=[.!?])\s+', response)
            response = parts[0] if parts else response[:180]
        
        return response
    
    # ============================================
    # DETECTION METHODS
    # ============================================
    
    def _identity_confirmed(self, text: str) -> bool:
        """User confirmed their identity."""
        patterns = [
            r'^(yes|yeah|yep|yup|speaking|correct|this is|that\'?s me)',
            r'(yes|yeah),?\s*(this is|speaking|it\'?s me)',
            r'^(uh huh|mhm|mm hmm)',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _wrong_person(self, text: str) -> bool:
        """Wrong person answered."""
        patterns = [
            r'wrong (number|person)',
            r'(not|isn\'?t)\s*(me|him|her|here)',
            r'^no[,.]?\s*(this isn\'?t|wrong|not)',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _says_has_insurance(self, text: str) -> bool:
        """User says they have insurance."""
        if any(neg in text for neg in ["don't", "dont", "no ", "not "]):
            return False
        patterns = [
            r'(i|we|yeah i) (have|got|do have)',
            r'^(yes|yeah|yep|i do)\b',
            r'i\'?m (covered|insured)',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _says_no_insurance(self, text: str) -> bool:
        """User says no insurance."""
        patterns = [
            r'(don\'?t|do not|dont) have',
            r'^(no|nope|nah)\b',
            r'no.*(insurance|coverage)',
            r'not (covered|insured)',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _user_confirms_check(self, text: str) -> bool:
        """
        User confirms they want to check eligibility.
        ONLY used after pitch question is asked.
        """
        patterns = [
            r'^(yes|yeah|yep|sure|okay|ok|yup)([,.\s!]|$)',
            r'^(go ahead|please|alright|fine|why not)',
            r'^(let\'?s|lets) (do|check|go|see)',
            r'(sounds good|i\'?m down|let\'?s do it)',
            r'(check|verify|look).*(please|it|that)',
            r'(sure|yeah|yes).*(check|go ahead|please)',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _user_declines(self, text: str) -> bool:
        """User declines / not interested."""
        patterns = [
            r'(not|no) (interested|thanks|thank you)',
            r'^(no|nope|nah)([,.\s]|$)',
            r'(don\'?t|dont) (want|need|care)',
            r'^(i\'?m )?(good|fine|all set|okay)$',
            r'leave me alone',
            r'not (now|today|right now)',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _interested_in_savings(self, text: str) -> bool:
        """User interested in checking savings."""
        patterns = [
            r'(how much|what|could i|can i) save',
            r'(check|look|see|tell).*(save|saving|cheaper|less)',
            r'(overpaying|too much|expensive)',
            r'(yeah|yes|sure).*(check|look|worth)',
            r'(might be|could be|sounds) worth',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _is_dnc_request(self, text: str) -> bool:
        """Do not call request."""
        patterns = [
            r'(remove|take).*(me|number|off)',
            r'(don\'?t|stop|never) call',
            r'do not call',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _is_hostile(self, text: str) -> bool:
        """Hostile/abusive user - threats, abuse (immediate exit)."""
        # Questions are not hostile
        if 'is this' in text or 'are you' in text or '?' in text:
            return False
        return bool(re.search(r'(fuck you|fuck off|go to hell|piece of shit|sue you|call.*(police|lawyer|cops)|report you)', text))
    
    def _is_angry(self, text: str) -> bool:
        """Detect angry/frustrated user (de-escalate, exit after 2)."""
        # Don't count questions as angry
        if text.endswith('?') and not any(w in text for w in ['fuck', 'hell', 'damn']):
            return False
        patterns = [
            r'(what the|why the) (hell|fuck|heck)',
            r'(leave me alone|stop calling|quit calling)',
            r'(annoying|bothering|harassing)',
            r'(pissed|angry|mad|frustrated)',
            r'(get lost|go away|buzz off)',
            r'(sick of|tired of).*(calls|calling)',
            r'(damn|dammit|crap)',
            r'^(ugh|argh|seriously)',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _is_skeptical(self, text: str) -> bool:
        """Detect skeptical/doubtful user."""
        patterns = [
            r'(sounds? too good|what\'?s the catch|there\'?s always a catch)',
            r'(don\'?t believe|hard to believe|yeah right)',
            r'(how do i know|prove it|show me)',
            r'(suspicious|fishy|sketchy|shady)',
            r'(real company|real person|actually real)',
            r'(never heard of|who are you)',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _is_rushed(self, text: str) -> bool:
        """Detect rushed/busy user."""
        patterns = [
            r'(make it quick|be quick|hurry up)',
            r'(only have|got) (a )?(minute|second|sec)',
            r'(busy|running late|in a hurry)',
            r'(get to the point|what do you want)',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _is_positive(self, text: str) -> bool:
        """Detect positive/engaged user."""
        patterns = [
            r'^(great|awesome|perfect|sounds good|sure|okay|yes|yeah)',
            r'(tell me more|interested|that\'?s good|nice)',
            r'(thank you|thanks|appreciate)',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _detect_mood(self, text: str, state: 'ConversationState') -> Mood:
        """Detect user mood from text (lightweight, no latency impact)."""
        text_lower = text.lower()
        
        if self._is_angry(text_lower) or self._is_hostile(text_lower):
            return Mood.ANGRY
        if self._is_skeptical(text_lower) or self._asking_if_scam(text_lower):
            return Mood.SKEPTICAL
        if self._is_rushed(text_lower) or self._wants_callback(text_lower):
            return Mood.RUSHED
        if self._is_positive(text_lower):
            return Mood.POSITIVE
        if any(w in text_lower for w in ['annoyed', 'frustrated', 'ugh', 'stop']):
            return Mood.ANNOYED
        
        return state.mood  # Keep current mood if unclear
    
    def _is_greeting(self, text: str) -> bool:
        """User just said hello/hi without confirming identity."""
        # Short greetings that don't confirm identity
        patterns = [
            r'^(hello|hi|hey|yo|what\'?s up|sup|hi there|hello there)[\s.,!?]*$',
            r'^(good )?(morning|afternoon|evening)[\s.,!?]*$',
            r'^(hey|hi|hello)[,.]?\s*(how are you|what\'?s up)?[\s.,!?]*$',
        ]
        # Make sure it's short (just a greeting, not a full sentence)
        if len(text.split()) > 5:
            return False
        return any(re.search(p, text) for p in patterns)
    
    def _asking_who_is_this(self, text: str) -> bool:
        """User asking who is calling."""
        patterns = [
            r'(who|what).*(is this|are you|this is|calling)',
            r'who\'?s (this|calling|there)',
            r'(what|which) (company|business|organization)',
            r'where.*(calling from|are you from)',
            r'^who[\s.,!?]*$',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _asking_if_robot(self, text: str) -> bool:
        """User asking if talking to AI/robot."""
        patterns = [
            r'(are you|is this).*(robot|ai|bot|machine|computer|automated|real person)',
            r'am i (talking|speaking) to.*(robot|ai|bot|real|human|person)',
            r'(robot|ai|bot)\??$',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _asking_if_scam(self, text: str) -> bool:
        """User asking if this is a scam."""
        patterns = [
            r'(is this|are you|this).*(scam|fraud|fake|legit|legitimate)',
            r'(scam|fraud|fake)\??',
            r'trying to (scam|trick|fraud)',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _asking_to_hold(self, text: str) -> bool:
        """User asking to hold/wait."""
        patterns = [
            r'^(hold on|one (second|sec|moment)|wait|hang on)',
            r'(give me|just) (a )?(second|sec|moment|minute)',
            r'^wait\b',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _wants_callback(self, text: str) -> bool:
        """User wants to be called back later."""
        patterns = [
            r'call (me )?(back|later|another time)',
            r'(i\'?m |i am )?(busy|driving|at work|in a meeting)',
            r'(not|bad) (a good |right )?time',
            r'can\'?t talk (right )?now',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _has_government_insurance(self, text: str) -> bool:
        """User already has Medicare/Medicaid."""
        patterns = [
            r'(have|got|on|i\'?m on) (medicare|medicaid|medi-cal|tricare|va |veterans)',
            r'(medicare|medicaid|government) (insurance|coverage|plan)',
        ]
        return any(re.search(p, text) for p in patterns)
    
    def _response_has_transfer(self, response: str) -> bool:
        """Check if LLM response indicates transfer."""
        r = response.lower()
        return any(p in r for p in ['connecting you', 'connect you', 'transfer', 'one moment'])
    
    def _response_has_goodbye(self, response: str) -> bool:
        """Check if LLM response indicates end."""
        r = response.lower()
        return any(p in r for p in ['take care', 'have a good', 'goodbye', 'bye bye'])
    
    def _get_tts_style(self, user_text: str, response: str, state: 'ConversationState' = None) -> str:
        """
        Get TTS style based on user mood and context.
        Styles: neutral, calm, firm, convincing
        
        Style selection:
        - ANGRY/ANNOYED → calm (soothing, de-escalate)
        - SKEPTICAL → convincing (confident, build trust)
        - RUSHED → firm (direct, efficient)
        - POSITIVE → neutral (maintain rapport)
        - Transfer/pitch → convincing (close the deal)
        """
        # Use mood tracking if available
        if state and hasattr(state, 'mood'):
            if state.mood == Mood.ANGRY or state.mood == Mood.ANNOYED:
                return "calm"
            if state.mood == Mood.SKEPTICAL:
                return "convincing"
            if state.mood == Mood.RUSHED:
                return "firm"
        
        # Fallback: keyword detection
        if any(w in user_text for w in ['angry', 'annoyed', 'stop', 'fuck', 'hell', 'damn', 'ugh']):
            return "calm"
        
        if any(w in user_text for w in ['busy', 'quick', 'hurry', 'minute']):
            return "firm"
        
        if any(w in user_text for w in ['scam', 'fake', 'real', 'legit', 'trust']):
            return "convincing"
        
        # Response content based
        r = response.lower()
        if any(w in r for w in ['connect', 'check', 'qualify', 'free', 'save', 'eligibility']):
            return "convincing"
        
        return "neutral"
    
    def _maybe_advance_stage(self, state: ConversationState):
        """Advance stage if conversation is stuck."""
        if state.turn_count >= 3 and state.stage == Stage.OPENING:
            state.stage = Stage.INTRO
        elif state.turn_count >= 5 and state.stage == Stage.INTRO:
            state.stage = Stage.DISCOVERY
    
    # ============================================
    # ACTION HANDLERS
    # ============================================
    
    def _do_transfer(self, state: ConversationState) -> Tuple[str, str, ConversationState]:
        """Execute transfer."""
        state.ready_for_transfer = True
        state.transfer_number = self.transfer_number
        state.stage = Stage.TRANSFER
        response = "Perfect! Okay I'm gonna connect you right now with a specialist who can check your eligibility. They'll take great care of you. One sec!"
        state.add_message("assistant", response)
        logger.info("TRANSFER", call_id=state.call_id[:8])
        return response, "convincing", state
    
    def _end_call(self, state: ConversationState, message: str, reason: str) -> Tuple[str, str, ConversationState]:
        """End the call."""
        state.end_call = True
        state.end_reason = reason
        state.stage = Stage.CLOSING
        if reason == "dnc":
            state.dnc_requested = True
        state.add_message("assistant", message)
        logger.info("END", call_id=state.call_id[:8], reason=reason)
        return message, "calm", state
    
    # ============================================
    # PUBLIC INTERFACE
    # ============================================
    
    def should_transfer(self, state: ConversationState) -> bool:
        return state.ready_for_transfer and bool(self.transfer_number)
    
    def should_end_call(self, state: ConversationState) -> bool:
        return state.end_call or state.dnc_requested
    
    def get_transfer_number(self, state: ConversationState) -> str:
        return state.transfer_number or self.transfer_number


def get_brain(llm_client=None) -> LLMBrain:
    """Factory function."""
    return LLMBrain(llm_client=llm_client)
