import librosa
import numpy as np
import sys

def extract_forensic_properties(file_path: str):
    print(f"🔍 Analyzing Audio File: {file_path}")
    print("-" * 50)
    
    try:
        # Load the audio file natively (preserving original sample rate)
        y, sr = librosa.load(file_path, sr=None)
        print(f"Sample Rate: {sr} Hz | Duration: {librosa.get_duration(y=y, sr=sr):.2f} seconds\n")

        # ---------------------------------------------------------
        # 1. MFCC Variance (Micro-tremors and Pitch Stability)
        # ---------------------------------------------------------
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_variance = np.var(mfccs)
        print(f"➤ MFCC Variance:            {mfcc_variance:.2f}")

        # ---------------------------------------------------------
        # 2. High-Frequency Energy Ratio (The Brickwall Effect)
        # ---------------------------------------------------------
        # Calculate the Short-Time Fourier Transform (STFT)
        S = np.abs(librosa.stft(y))
        freqs = librosa.fft_frequencies(sr=sr)
        
        # Isolate frequencies above 8kHz
        high_freq_idx = np.where(freqs > 8000)[0]
        
        # Prevent division by zero if audio is completely silent
        total_energy = np.sum(S)
        if total_energy == 0:
            hf_energy_ratio = 0
        else:
            hf_energy_ratio = np.sum(S[high_freq_idx, :]) / total_energy
            
        print(f"➤ High-Frequency Ratio:     {hf_energy_ratio:.4f}")

        # ---------------------------------------------------------
        # 3. Spectral Centroid Mean (Brightness / Timbre)
        # ---------------------------------------------------------
        # Indicates where the "center of mass" of the spectrum is
        centroids = librosa.feature.spectral_centroid(y=y, sr=sr)
        centroid_mean = np.mean(centroids)
        print(f"➤ Spectral Centroid Mean:   {centroid_mean:.2f} Hz")

        # ---------------------------------------------------------
        # 4. Zero-Crossing Rate (Smoothness vs. Noise)
        # ---------------------------------------------------------
        # How often the audio wave crosses the zero-axis
        zcr = librosa.feature.zero_crossing_rate(y)
        zcr_mean = np.mean(zcr)
        print(f"➤ Zero-Crossing Rate Mean:  {zcr_mean:.4f}")

        print("-" * 50)
        return {
            "mfcc_variance": mfcc_variance,
            "hf_ratio": hf_energy_ratio,
            "centroid_mean": centroid_mean,
            "zcr_mean": zcr_mean
        }

    except Exception as e:
        print(f"❌ Error processing file: {e}")
        return None

if __name__ == "__main__":
    # Replace this with your target .wav file
    target_file = "live_recording.wav" 
    extract_forensic_properties(target_file)