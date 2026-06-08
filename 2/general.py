import sounddevice as sd
from scipy.io.wavfile import write
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import librosa
import numpy as np

# ==========================================
# 1. Audio Recording Configuration
# ==========================================
load_dotenv()

def record_audio_sample(filename="live_recording.wav", duration=5, sample_rate=44100):
    print("=" * 50)
    print(f"🎙️  RECORDING STARTED: Please speak into your microphone for {duration} seconds...")
    print("=" * 50)
    audio_data = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1)
    sd.wait()
    write(filename, sample_rate, audio_data)
    print(f"💾 File successfully saved as: '{filename}'\n")
    return filename


# ==========================================
# 2. Define the Signal Processing Tools
# ==========================================

@tool
def extract_audio_features(file_path: str) -> dict:
    """
    Analyzes an audio file using signal processing to extract real MFCCs and spectral data.
    """
    print(f"\n[Tool: Signal Processing] Loading and processing physical file: {file_path}...")
    
    try:
        y, sr = librosa.load(file_path, sr=None)
        
        # 1. Extract real MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        actual_variance = np.var(mfccs)
        
        # 2. Check High-Frequency Energy (above 8kHz)
        S = np.abs(librosa.stft(y))
        freqs = librosa.fft_frequencies(sr=sr)
        high_freq_idx = np.where(freqs > 8000)[0]
        hf_energy_ratio = np.sum(S[high_freq_idx, :]) / np.sum(S)
        
        print(f"[Tool: Signal Processing] Real Math Done! Variance: {actual_variance:.2f}, HF Ratio: {hf_energy_ratio:.4f}")

        # ---------------------------------------------------------
        # ⚙️ CALIBRATED FOR YOUR HARDWARE/AI
        # - AI variance was ~7000, Human was ~38000. Set threshold at 20000.
        # - AI HF was ~0.089, Human was ~0.066. Flag anything artificially high (> 0.08).
        # ---------------------------------------------------------
        variance_status = "unnatural_stability" if actual_variance < 20000 else "normal_human"
        energy_status = "artificially_crisp" if hf_energy_ratio > 0.08 else "normal_human"
        
        return {
            "status": "success",
            "mfcc_variance": variance_status,
            "high_freq_energy": energy_status,
        }
        
    except Exception as e:
        return {"status": "error", "message": f"Failed to process audio: {str(e)}"}
    

@tool
def analyze_synthetic_artifacts(spectral_data: dict) -> dict:
    """
    Analyzes extracted audio features for signs of AI generation.
    """
    print(f"\n[Tool: Cyber Forensics] Auditing spectral characteristics for deepfake footprints...")
    
    anomalies_found = []
    confidence_score = 0.0
    
    # Updated rule: Flag if the audio is suspiciously "HD" or crisp
    if spectral_data.get("high_freq_energy") == "artificially_crisp":
        anomalies_found.append("Unnaturally high/crisp high-frequency energy (Over-rendered AI audio signature)")
        confidence_score += 45.0
        
    # Updated rule: Flag if the pitch/tone is mathematically too stable
    if spectral_data.get("mfcc_variance") == "unnatural_stability":
        anomalies_found.append("Unnatural pitch stability / Lack of organic human vocal dynamics")
        confidence_score += 45.0

    is_deepfake = confidence_score >= 40.0

    return {
        "is_deepfake": is_deepfake,
        "confidence": f"{confidence_score}%",
        "detected_anomalies": anomalies_found
    }

tools = [extract_audio_features, analyze_synthetic_artifacts]


# ==========================================
# 3. Set up the LLM and Agent Logic
# ==========================================

llm = ChatGroq(model="qwen/qwen3-32b", temperature=0)

system_message = """
You are an autonomous Cyber Security Audio Forensics Agent. 
Your goal is to investigate audio files for potential deepfakes using signal processing.

WORKFLOW:
1. When given an audio file, ALWAYS use 'extract_audio_features' first.
2. Pass the resulting data to 'analyze_synthetic_artifacts' to check for AI generation.
3. Present a final, professional Threat Intelligence Report to the user detailing your findings and the final verdict.
"""

graph = create_agent(
    model=llm, 
    tools=tools, 
    system_prompt=system_message
)


# ==========================================
# 4. Pipeline Execution
# ==========================================

if __name__ == "__main__":
    
    # Run the real mathematical analysis on your specific file
    recorded_file = "test_audio.wav" 
    
    user_input = f"Please analyze the audio file '{recorded_file}' for potential deepfake artifacts."
    
    print("-" * 60)
    print(f"Prompting Agent: {user_input}")
    print("Agent execution sequence initiated...")
    print("-" * 60)
    
    inputs = {"messages": [HumanMessage(content=user_input)]}
    
    for event in graph.stream(inputs, stream_mode="values"):
        latest_message = event["messages"][-1]
        
        if latest_message.type == "ai":
            if latest_message.tool_calls:
                for tool_call in latest_message.tool_calls:
                    print(f"⚙️  Agent Routing -> Executing Tool: {tool_call['name']}\n")
            elif latest_message.content:
                print("\n" + "=" * 60)
                print("📋 FINAL FORENSIC THREAT REPORT:")
                print("=" * 60)
                print(latest_message.content)