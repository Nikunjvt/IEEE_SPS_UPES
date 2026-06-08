"""
LangGraph ReAct Agent — Deepfake Audio Detector
================================================
Identifies whether a WAV file is a real human voice or an AI-generated deepfake.
 
Architecture:
  - ReAct agent loop (Reason -> Act -> Observe -> Reason...)
  - 6 specialist acoustic tools
  - LangGraph StateGraph with conditional edges
  - Final structured verdict node
 
Requirements:
    pip install langgraph langchain langchain-groq librosa numpy scipy soundfile
 
Usage:
    export GROQ_API_KEY="gsk_..."
    python deepfake_audio_agent.py --file your_audio.wav
"""
 
import os
import json
import argparse
import warnings
warnings.filterwarnings("ignore")
 
from typing import TypedDict, Annotated, Sequence, Literal
import operator
 
import numpy as np
import librosa
import scipy.signal
import soundfile as sf
 
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
 
 
# ---------------------------------------------
#  AGENT STATE
# ---------------------------------------------
 
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    audio_path: str
    tool_results: Annotated[dict, lambda a, b: {**a, **b}]
    final_verdict: str
 
 
# ---------------------------------------------
#  AUDIO LOADING HELPER
# ---------------------------------------------
 
def _load_audio(path: str, sr: int = 22050):
    """Load a WAV file. Returns (y, sr) or raises ValueError."""
    if not os.path.exists(path):
        raise ValueError(f"File not found: {path}")
    y, sr_orig = librosa.load(path, sr=sr, mono=True)
    if len(y) < sr * 0.5:
        raise ValueError("Audio too short (< 0.5 s). Cannot analyse.")
    return y, sr
 
 
# ---------------------------------------------
#  TOOL 1 — MFCC VARIANCE  (micro-tremor)
# ---------------------------------------------
 
@tool
def analyze_mfcc_variance(audio_path: str) -> str:
    """
    Compute MFCC variance for the audio file.
    High variance = organic human chaos (micro-tremors, breath).
    Low variance  = mathematically smooth TTS output.
    This is the STRONGEST single deepfake indicator.
    Values below 10,000 are a strong AI signal regardless of other metrics.
    """
    try:
        y, sr = _load_audio(audio_path)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        variance = float(np.var(mfccs))
 
        if variance > 30_000:
            label = "HUMAN"
            reason = "Very high dynamic variance — organic vocal micro-tremors confirmed."
        elif variance > 15_000:
            label = "LIKELY_HUMAN"
            reason = "Moderate-high variance — plausible human, could be expressive TTS."
        elif variance > 8_000:
            label = "UNCERTAIN"
            reason = "Moderate variance — borderline; modern AI can reach this range."
        elif variance > 3_000:
            label = "LIKELY_AI"
            reason = "Low variance — suspiciously smooth. Strong AI indicator."
        else:
            label = "AI"
            reason = "Very low variance — hallmark of TTS or heavily quantised vocoder."
 
        return json.dumps({
            "tool": "mfcc_variance",
            "value": round(variance, 2),
            "label": label,
            "reason": reason,
            "human_range": "20000-45000 (raw mic recording)",
            "ai_threshold": "< 10000 is strong AI signal"
        })
    except Exception as e:
        return json.dumps({"tool": "mfcc_variance", "error": str(e)})
 
 
# ---------------------------------------------
#  TOOL 2 — SPECTRAL CENTROID  (brightness)
# ---------------------------------------------
 
@tool
def analyze_spectral_centroid(audio_path: str) -> str:
    """
    Compute mean spectral centroid (Hz).
    Clean speech sits around 1500-3000 Hz.
    WARNING: High values (>5000 Hz) usually mean broadband mic noise, NOT human voice.
    Low confidence tool — use only to support other findings.
    """
    try:
        y, sr = _load_audio(audio_path)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        mean_c = float(np.mean(centroid))
 
        if mean_c > 6000:
            label = "NOISY_RECORDING"
            reason = "Very high centroid — dominated by broadband mic noise. Unreliable for verdict."
        elif mean_c > 3500:
            label = "UNCERTAIN"
            reason = "Elevated centroid — possible room noise or artificially boosted highs."
        elif 1500 <= mean_c <= 3500:
            label = "NORMAL_SPEECH"
            reason = "Centroid in expected speech band — consistent with clean human OR clean TTS."
        else:
            label = "LIKELY_AI"
            reason = "Very low centroid — possible heavy low-pass filtering from older vocoder."
 
        return json.dumps({
            "tool": "spectral_centroid",
            "value_hz": round(mean_c, 2),
            "label": label,
            "reason": reason,
            "caveat": "LOW CONFIDENCE TOOL — high centroid usually means mic noise, not human voice."
        })
    except Exception as e:
        return json.dumps({"tool": "spectral_centroid", "error": str(e)})
 
 
# ---------------------------------------------
#  TOOL 3 — ZERO-CROSSING RATE  (crispness)
# ---------------------------------------------
 
@tool
def analyze_zero_crossing_rate(audio_path: str) -> str:
    """
    Compute mean Zero-Crossing Rate (ZCR).
    Human consonants (S, T, F) produce sharp noise bursts raising ZCR.
    AI vocoders blur consonants, lowering ZCR.
    WARNING: Background mic noise also raises ZCR — low confidence tool.
    """
    try:
        y, sr = _load_audio(audio_path)
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        mean_zcr = float(np.mean(zcr))
        std_zcr  = float(np.std(zcr))
 
        if mean_zcr > 0.18:
            label = "NOISY_OR_HUMAN"
            reason = "High ZCR — real consonants OR mic noise. Cannot distinguish without denoising."
        elif mean_zcr > 0.10:
            label = "LIKELY_HUMAN"
            reason = "ZCR in expected speech range with reasonable consonant articulation."
        elif mean_zcr > 0.06:
            label = "UNCERTAIN"
            reason = "Moderate ZCR — borderline; some TTS systems achieve this."
        else:
            label = "LIKELY_AI"
            reason = "Low ZCR — consonants blurred; classic neural vocoder smoothing."
 
        return json.dumps({
            "tool": "zero_crossing_rate",
            "mean": round(mean_zcr, 4),
            "std":  round(std_zcr, 4),
            "label": label,
            "reason": reason,
            "caveat": "LOW CONFIDENCE TOOL — contaminated by background mic noise.",
            "human_range": "0.05-0.15 (clean recording)"
        })
    except Exception as e:
        return json.dumps({"tool": "zero_crossing_rate", "error": str(e)})
 
 
# ---------------------------------------------
#  TOOL 4 — HIGH-FREQUENCY RATIO  (vocoder brickwall)
# ---------------------------------------------
 
@tool
def analyze_high_frequency_ratio(audio_path: str) -> str:
    """
    Compute ratio of energy above 8kHz to total energy.
    Old vocoders: near-zero above 8kHz (brickwall cut-off) -> < 0.02
    Modern TTS (ElevenLabs): over-generates HD highs -> > 0.10
    Real laptop mic: 0.04-0.08 (hardware roll-off)
    Both extremes (too low OR too high) suggest AI.
    """
    try:
        y, sr = _load_audio(audio_path)
        freqs   = np.fft.rfftfreq(len(y), 1 / sr)
        fft_mag = np.abs(np.fft.rfft(y))
 
        total_energy = np.sum(fft_mag ** 2) + 1e-12
        hf_energy    = np.sum(fft_mag[freqs > 8000] ** 2)
        ratio        = float(hf_energy / total_energy)
 
        if ratio < 0.02:
            label = "LIKELY_AI_OLD"
            reason = "Near-zero HF energy — classic vocoder brickwall. Strong deepfake indicator."
        elif ratio < 0.04:
            label = "LIKELY_AI"
            reason = "Low HF energy — possibly filtered TTS output."
        elif ratio <= 0.09:
            label = "HUMAN_OR_NORMAL"
            reason = "HF ratio in expected range for typical microphone recording."
        elif ratio <= 0.13:
            label = "POSSIBLY_AI_PREMIUM"
            reason = "High HF energy — premium TTS over-generating crisp frequencies OR pro mic."
        else:
            label = "LIKELY_AI_PREMIUM"
            reason = "Very high HF energy — exceeds typical physical mic capability. AI indicator."
 
        return json.dumps({
            "tool": "high_frequency_ratio",
            "ratio": round(ratio, 4),
            "percent": round(ratio * 100, 2),
            "label": label,
            "reason": reason,
            "human_range": "0.04-0.08 (laptop mic)",
            "note": "Both too-low (<0.02) and too-high (>0.10) suggest AI synthesis."
        })
    except Exception as e:
        return json.dumps({"tool": "high_frequency_ratio", "error": str(e)})
 
 
# ---------------------------------------------
#  TOOL 5 — PITCH STABILITY  (F0 regularity)
# ---------------------------------------------
 
@tool
def analyze_pitch_stability(audio_path: str) -> str:
    """
    Extract F0 contour and measure coefficient of variation (CV).
    Human pitch wavers naturally — CV typically > 0.20.
    AI voices produce pitch that is too stable (low CV) or
    artificially modulated in suspiciously regular patterns.
    HIGH CONFIDENCE tool — not affected by background noise.
    """
    try:
        y, sr = _load_audio(audio_path)
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7")
        )
        voiced_f0 = f0[voiced_flag & ~np.isnan(f0)]
 
        if len(voiced_f0) < 10:
            return json.dumps({
                "tool": "pitch_stability",
                "label": "INSUFFICIENT_DATA",
                "reason": "Not enough voiced frames detected. Audio may be too short or noisy."
            })
 
        mean_f0 = float(np.mean(voiced_f0))
        std_f0  = float(np.std(voiced_f0))
        cv      = float(std_f0 / mean_f0) if mean_f0 > 0 else 0
 
        if cv > 0.25:
            label = "HUMAN"
            reason = "High pitch variation — natural biological irregularity confirmed."
        elif cv > 0.15:
            label = "LIKELY_HUMAN"
            reason = "Moderate pitch variation — within normal human range."
        elif cv > 0.08:
            label = "UNCERTAIN"
            reason = "Lower pitch variation — calm speaker OR expressive TTS."
        else:
            label = "LIKELY_AI"
            reason = "Very stable pitch — suspiciously regular, typical of TTS synthesis."
 
        return json.dumps({
            "tool": "pitch_stability",
            "mean_f0_hz": round(mean_f0, 2),
            "std_f0_hz":  round(std_f0, 2),
            "coefficient_of_variation": round(cv, 4),
            "voiced_frames": int(len(voiced_f0)),
            "label": label,
            "reason": reason,
            "note": "HIGH CONFIDENCE tool — unaffected by background noise."
        })
    except Exception as e:
        return json.dumps({"tool": "pitch_stability", "error": str(e)})
 
 
# ---------------------------------------------
#  TOOL 6 — NOISE FLOOR ANALYSIS  (environment)
# ---------------------------------------------
 
@tool
def analyze_noise_floor(audio_path: str) -> str:
    """
    Analyse noise floor using TEXTURE (not just level).
    Real mic noise fluctuates organically -> high coefficient of variation (CV).
    TTS synthetic room-tone is statistically flat -> low CV.
    WARNING: Modern TTS (ElevenLabs) ADDS fake room noise to fool RMS-level checks.
    Use noise_texture_cv as primary signal, NOT noise_floor_rms.
    HIGH CONFIDENCE tool when CV is clearly high or low.
    """
    try:
        y, sr = _load_audio(audio_path)
        frame_len = int(0.025 * sr)  # 25ms frames
        hop       = int(0.010 * sr)  # 10ms hop
 
        rms_frames = np.array([
            np.sqrt(np.mean(y[i:i+frame_len]**2))
            for i in range(0, len(y) - frame_len, hop)
        ])
 
        noise_floor = float(np.percentile(rms_frames, 10))
        dynamic_range_db = float(
            20 * np.log10(np.max(rms_frames) / (noise_floor + 1e-12))
        )
 
        # Noise TEXTURE: CV of the quietest 20% of frames
        # Organic mic noise = irregular (high CV)
        # Synthetic TTS room-tone = uniform (low CV)
        quiet_threshold = float(np.percentile(rms_frames, 20))
        quiet_frames = rms_frames[rms_frames <= quiet_threshold]
        noise_cv = float(np.std(quiet_frames) / (np.mean(quiet_frames) + 1e-12))
 
        if noise_cv > 0.6 and noise_floor > 0.0005:
            label = "HUMAN"
            reason = (
                f"Organic noise texture (CV={noise_cv:.2f}) with measurable floor — "
                "consistent with real microphone in a physical room."
            )
        elif noise_cv > 0.4:
            label = "LIKELY_HUMAN"
            reason = (
                f"Moderately irregular noise (CV={noise_cv:.2f}) — "
                "plausible real recording, possibly in a quiet/treated room."
            )
        elif noise_cv > 0.2:
            label = "UNCERTAIN"
            reason = (
                f"Semi-regular noise texture (CV={noise_cv:.2f}) — "
                "could be noise-cancelled real audio OR synthetic TTS room-tone."
            )
        else:
            label = "LIKELY_AI"
            reason = (
                f"Suspiciously uniform noise (CV={noise_cv:.2f}) — "
                "flat statistical noise is a hallmark of TTS-generated room-tone."
            )
 
        return json.dumps({
            "tool": "noise_floor",
            "noise_floor_rms": round(noise_floor, 6),
            "dynamic_range_db": round(dynamic_range_db, 2),
            "noise_texture_cv": round(noise_cv, 4),
            "label": label,
            "reason": reason,
            "warning": (
                "Modern TTS (ElevenLabs) adds synthetic room noise — do NOT rely on "
                "noise_floor_rms alone. noise_texture_cv is the reliable signal."
            )
        })
    except Exception as e:
        return json.dumps({"tool": "noise_floor", "error": str(e)})
 
 
# ---------------------------------------------
#  TOOL REGISTRY
# ---------------------------------------------
 
TOOLS = [
    analyze_mfcc_variance,
    analyze_spectral_centroid,
    analyze_zero_crossing_rate,
    analyze_high_frequency_ratio,
    analyze_pitch_stability,
    analyze_noise_floor,
]
 
TOOL_NODE = ToolNode(TOOLS)
 
 
# ---------------------------------------------
#  LLM SETUP
# ---------------------------------------------
 
def build_llm():
    llm = ChatGroq(
        model="llama-3.3-70b-versatile", #qwen
        temperature=0,
        groq_api_key=os.environ.get("GROQ_API_KEY")
    )
    return llm.bind_tools(TOOLS)
 
 
# ---------------------------------------------
#  SYSTEM PROMPT
# ---------------------------------------------
 
SYSTEM_PROMPT = """You are a forensic audio analyst specialising in deepfake voice detection.
 
Your task: determine whether a WAV file is a REAL HUMAN VOICE or an AI-GENERATED DEEPFAKE.
 
You have 6 acoustic analysis tools. Run ALL 6 before forming any verdict.
 
TOOL RELIABILITY RANKING (highest to lowest):
1. analyze_mfcc_variance       [STRONGEST] — MFCC variance < 10,000 is a hard AI signal.
                                             Cannot be easily faked by modern TTS.
2. analyze_pitch_stability     [HIGH]      — Human CV typically > 0.20.
                                             Not affected by background noise.
3. analyze_noise_floor         [HIGH]      — Use noise_texture_cv, NOT noise_floor_rms.
                                             ElevenLabs ADDS fake room noise to fool RMS checks.
                                             Low noise_texture_cv (< 0.3) = synthetic noise = AI.
4. analyze_high_frequency_ratio [MEDIUM]   — Both < 0.02 AND > 0.10 suggest AI.
                                             Range 0.04-0.08 = typical real mic.
5. analyze_spectral_centroid   [LOW]       — Heavily contaminated by mic noise. Low weight.
6. analyze_zero_crossing_rate  [LOW]       — Heavily contaminated by mic noise. Low weight.
 
DECISION RULES:
- If MFCC variance < 10,000 AND pitch CV < 0.15 → verdict is AI regardless of other metrics.
- If MFCC variance > 25,000 AND pitch CV > 0.20 AND noise_texture_cv > 0.5 → verdict is HUMAN.
- Require at least 3 converging indicators for HIGH confidence.
- Never over-weight centroid or ZCR alone.
- Modern AI (ElevenLabs, etc.) deliberately adds synthetic noise — do not be fooled by
  a high noise_floor_rms value alone.
 
FINAL VERDICT FORMAT:
- Overall verdict: HUMAN / LIKELY_HUMAN / UNCERTAIN / LIKELY_AI / AI
- Confidence: HIGH / MEDIUM / LOW
- Key evidence: the 2-3 strongest indicators with their values
- Caveats: reasons the verdict could be wrong
- Reliability note: limitations of acoustic-only analysis
"""
 
 
# ---------------------------------------------
#  GRAPH NODES
# ---------------------------------------------
 
def agent_node(state: AgentState):
    """ReAct reasoning step — LLM decides which tool to call next."""
    llm = build_llm()
    messages = state["messages"]
 
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)
 
    response = llm.invoke(messages)
    return {"messages": [response]}
 
 
def tools_node(state: AgentState):
    """Execute the tool the LLM requested."""
    return TOOL_NODE.invoke(state)
 
 
def should_continue(state: AgentState) -> Literal["tools", "end"]:
    """Route: tool_calls present -> tools; else -> end."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"
 
 
# ---------------------------------------------
#  GRAPH ASSEMBLY
# ---------------------------------------------
 
def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "end": END}
    )
    graph.add_edge("tools", "agent")
    return graph.compile()
 
 
# ---------------------------------------------
#  PUBLIC ENTRY POINT
# ---------------------------------------------
 
def run_deepfake_agent(audio_path: str, verbose: bool = True) -> dict:
    """
    Run the ReAct deepfake detection agent on a WAV file.
 
    Args:
        audio_path: Path to the .wav file to analyse.
        verbose:    Print tool calls and final verdict to stdout.
 
    Returns:
        dict with keys: verdict_text, messages
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
 
    graph = build_graph()
 
    initial_state: AgentState = {
        "messages": [
            HumanMessage(
                content=(
                    f"Please analyse this audio file for deepfake indicators: {audio_path}\n\n"
                    "Run all 6 acoustic tools, reason carefully about each result "
                    "using the reliability ranking, and provide your final forensic verdict."
                )
            )
        ],
        "audio_path": audio_path,
        "tool_results": {},
        "final_verdict": "",
    }
 
    if verbose:
        print(f"\n{'='*60}")
        print(f"  DEEPFAKE AUDIO DETECTION AGENT")
        print(f"  File: {audio_path}")
        print(f"{'='*60}\n")
 
    final_state = None
    for step in graph.stream(initial_state, stream_mode="values"):
        final_state = step
        if verbose:
            last_msg = step["messages"][-1]
            if isinstance(last_msg, AIMessage):
                if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                    for tc in last_msg.tool_calls:
                        print(f"[TOOL CALL] -> {tc['name']}")
                else:
                    print("\n[FINAL ANALYSIS]\n")
                    print(last_msg.content)
            elif isinstance(last_msg, ToolMessage):
                try:
                    data = json.loads(last_msg.content)
                    val = data.get("value",
                          data.get("ratio",
                          data.get("mean",
                          data.get("noise_texture_cv",
                          data.get("coefficient_of_variation", "")))))
                    print(f"  [OK] {data.get('tool','?'):30s} | {data.get('label',''):20s} | {val}")
                except Exception:
                    pass
 
    verdict_text = ""
    if final_state:
        for msg in reversed(final_state["messages"]):
            if isinstance(msg, AIMessage) and msg.content:
                verdict_text = msg.content
                break
 
    return {
        "verdict_text": verdict_text,
        "messages": final_state["messages"] if final_state else []
    }
 
 
# ---------------------------------------------
#  CLI
# ---------------------------------------------
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LangGraph ReAct Agent — Deepfake Audio Detector"
    )
    parser.add_argument("--file", "-f", required=True,
                        help="Path to the WAV file to analyse")
    parser.add_argument("--api-key", "-k", default=None,
                        help="Groq API key (or set GROQ_API_KEY env var)")
    args = parser.parse_args()
 
    if args.api_key:
        os.environ["GROQ_API_KEY"] = args.api_key
 
    if not os.environ.get("GROQ_API_KEY"):
        print("ERROR: Set GROQ_API_KEY environment variable or pass --api-key gsk_...")
        exit(1)
 
    run_deepfake_agent(args.file, verbose=True)