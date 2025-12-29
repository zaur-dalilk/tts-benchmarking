"""
TTS Latency Benchmark Script
Compares ElevenLabs, Cartesia, and Resemble.ai

Each provider generates audio 10 times with latency measurements.
Full scoreboard with 1st, 2nd, 3rd place rankings.
"""

import os
import time
import base64
import statistics
from dataclasses import dataclass
from typing import Optional

import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


# =============================================================================
# Configuration - Replace with your voice IDs and reference audio
# =============================================================================

@dataclass
class TTSConfig:
    # ElevenLabs
    elevenlabs_api_key: str = os.getenv("ELEVENLABS_API_KEY", "YOUR_ELEVENLABS_API_KEY")
    elevenlabs_voice_id: str = "XdqI7Ak2zOx7vHl03L2M"
    elevenlabs_model_id: str = "eleven_turbo_v2_5"  # Turbo model for lower latency
    elevenlabs_output_format: str = "mp3_44100_128"  # Options: mp3_44100_128, mp3_44100_192, pcm_16000, pcm_22050, pcm_24000, pcm_44100, ulaw_8000

    # Cartesia
    cartesia_api_key: str = os.getenv("CARTESIA_API_KEY", "YOUR_CARTESIA_API_KEY")
    cartesia_voice_id: str = "37ee814e-f18b-408a-bfda-d419d090e568"
    cartesia_model_id: str = "sonic-3"  # Turbo model for lower latency
    cartesia_output_format: str = "mp3"  # Options: mp3, wav, raw (mp3 is ~10x smaller than wav)

    # Resemble.ai
    resemble_api_key: str = os.getenv("RESEMBLE_API_KEY", "YOUR_RESEMBLE_API_KEY")
    resemble_voice_uuid: str = "2a22361f"

    # Benchmark settings
    num_runs: int = 5
    output_dir: str = "audio_outputs"


config = TTSConfig()


# =============================================================================
# ElevenLabs TTS
# =============================================================================

def generate_elevenlabs(text: str, run_number: int) -> dict:
    """Generate audio using ElevenLabs API with streaming for TTFB measurement."""
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{config.elevenlabs_voice_id}/stream"

    # Determine content type based on format
    output_format = config.elevenlabs_output_format
    if output_format.startswith("mp3"):
        file_ext = "mp3"
    elif output_format.startswith("pcm") or output_format.startswith("ulaw"):
        file_ext = "wav"
    else:
        file_ext = "mp3"

    headers = {
        "Accept": "audio/mpeg",
        "Content-Type": "application/json",
        "xi-api-key": config.elevenlabs_api_key,
    }

    payload = {
        "text": text,
        "model_id": config.elevenlabs_model_id,
        "output_format": output_format,
        "voice_settings": {
            "stability": 0.5,
            "similarity_boost": 0.5,
        }
    }

    start_time = time.perf_counter()
    ttfb_ms = None

    try:
        # Use streaming to measure TTFB
        response = requests.post(url, json=payload, headers=headers, stream=True)
        response.raise_for_status()

        # Collect chunks and measure TTFB
        chunks = []
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                if ttfb_ms is None:
                    ttfb_ms = (time.perf_counter() - start_time) * 1000
                chunks.append(chunk)

        end_time = time.perf_counter()
        total_latency_ms = (end_time - start_time) * 1000

        # Combine chunks
        audio_content = b''.join(chunks)

        # Save audio
        output_path = os.path.join(config.output_dir, f"elevenlabs_run{run_number}.{file_ext}")
        with open(output_path, "wb") as f:
            f.write(audio_content)

        return {
            "success": True,
            "latency_ms": total_latency_ms,
            "ttfb_ms": ttfb_ms,
            "output_path": output_path,
            "audio_size_bytes": len(audio_content),
        }

    except Exception as e:
        end_time = time.perf_counter()
        return {
            "success": False,
            "latency_ms": (end_time - start_time) * 1000,
            "ttfb_ms": ttfb_ms,
            "error": str(e),
        }


# =============================================================================
# Cartesia TTS
# =============================================================================

def generate_cartesia(text: str, run_number: int) -> dict:
    """Generate audio using Cartesia SSE streaming API for TTFB measurement."""
    url = "https://api.cartesia.ai/tts/sse"

    headers = {
        "Cartesia-Version": "2025-04-16",
        "X-API-Key": config.cartesia_api_key,
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    # For streaming, use raw PCM format (lowest overhead)
    output_format_config = {
        "container": "raw",
        "encoding": "pcm_s16le",
        "sample_rate": 24000,
    }
    file_ext = "raw"

    payload = {
        "transcript": text,
        "model_id": config.cartesia_model_id,
        "voice": {
            "mode": "id",
            "id": config.cartesia_voice_id,
        },
        "language": "en",
        "output_format": output_format_config,
    }

    start_time = time.perf_counter()
    ttfb_ms = None

    try:
        # Use streaming SSE endpoint
        response = requests.post(url, json=payload, headers=headers, stream=True)
        response.raise_for_status()

        # Parse SSE and collect audio chunks
        audio_chunks = []
        for line in response.iter_lines():
            if line:
                line_str = line.decode('utf-8')
                if line_str.startswith('data:'):
                    if ttfb_ms is None:
                        ttfb_ms = (time.perf_counter() - start_time) * 1000

                    # Parse JSON data
                    try:
                        import json
                        data = json.loads(line_str[5:].strip())
                        if 'data' in data and data['data']:
                            # Decode base64 audio chunk
                            chunk = base64.b64decode(data['data'])
                            audio_chunks.append(chunk)
                    except (json.JSONDecodeError, KeyError):
                        pass

        end_time = time.perf_counter()
        total_latency_ms = (end_time - start_time) * 1000

        # Combine chunks
        audio_content = b''.join(audio_chunks)

        # Save audio
        output_path = os.path.join(config.output_dir, f"cartesia_run{run_number}.{file_ext}")
        with open(output_path, "wb") as f:
            f.write(audio_content)

        return {
            "success": True,
            "latency_ms": total_latency_ms,
            "ttfb_ms": ttfb_ms,
            "output_path": output_path,
            "audio_size_bytes": len(audio_content),
        }

    except Exception as e:
        end_time = time.perf_counter()
        return {
            "success": False,
            "latency_ms": (end_time - start_time) * 1000,
            "ttfb_ms": ttfb_ms,
            "error": str(e),
        }


# =============================================================================
# Resemble.ai TTS
# =============================================================================

def generate_resemble(text: str, run_number: int) -> dict:
    """Generate audio using Resemble.ai streaming API for TTFB measurement."""
    url = "https://f.cluster.resemble.ai/stream"

    headers = {
        "Authorization": f"Bearer {config.resemble_api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "voice_uuid": config.resemble_voice_uuid,
        "data": text,
        "sample_rate": 22050,  # Resemble streaming supports specific sample rates
        "precision": "PCM_16",
    }

    start_time = time.perf_counter()
    ttfb_ms = None

    try:
        # Use streaming endpoint
        response = requests.post(url, json=payload, headers=headers, stream=True)
        response.raise_for_status()

        # Collect streamed audio chunks
        chunks = []
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                if ttfb_ms is None:
                    ttfb_ms = (time.perf_counter() - start_time) * 1000
                chunks.append(chunk)

        end_time = time.perf_counter()
        total_latency_ms = (end_time - start_time) * 1000

        # Combine chunks (streaming returns WAV with header)
        audio_content = b''.join(chunks)

        # Save audio
        output_path = os.path.join(config.output_dir, f"resemble_run{run_number}.wav")
        with open(output_path, "wb") as f:
            f.write(audio_content)

        return {
            "success": True,
            "latency_ms": total_latency_ms,
            "ttfb_ms": ttfb_ms,
            "output_path": output_path,
            "audio_size_bytes": len(audio_content),
        }

    except Exception as e:
        end_time = time.perf_counter()
        return {
            "success": False,
            "latency_ms": (end_time - start_time) * 1000,
            "ttfb_ms": ttfb_ms,
            "error": str(e),
        }


# =============================================================================
# Benchmark Runner
# =============================================================================

def run_benchmark(text: str) -> dict:
    """Run the complete benchmark across all providers."""

    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)

    results = {
        "text": text,
        "text_length": len(text),
        "providers": {}
    }

    providers = [
        ("ElevenLabs", generate_elevenlabs),
        ("Cartesia", generate_cartesia),
        ("Resemble.ai", generate_resemble),
    ]

    for provider_name, generate_func in providers:
        print(f"\n{'='*60}")
        print(f"Testing {provider_name} (streaming)")
        print('='*60)

        provider_results = {
            "runs": [],
            "latencies_ms": [],
            "ttfb_ms": [],
        }

        for run in range(1, config.num_runs + 1):
            print(f"\n  Run {run}/{config.num_runs}...", end=" ")

            result = generate_func(text, run)
            provider_results["runs"].append(result)

            if result["success"]:
                provider_results["latencies_ms"].append(result["latency_ms"])
                if result.get("ttfb_ms") is not None:
                    provider_results["ttfb_ms"].append(result["ttfb_ms"])
                ttfb_str = f"TTFB: {result.get('ttfb_ms', 0):.0f}ms" if result.get("ttfb_ms") else "TTFB: N/A"
                print(f"✓ Total: {result['latency_ms']:.0f}ms | {ttfb_str} | {result['audio_size_bytes']} bytes")
            else:
                print(f"✗ Failed: {result.get('error', 'Unknown error')}")

        # Calculate statistics
        if provider_results["latencies_ms"]:
            latencies = provider_results["latencies_ms"]
            ttfb_list = provider_results["ttfb_ms"]

            provider_results["stats"] = {
                "min_ms": min(latencies),
                "max_ms": max(latencies),
                "avg_ms": statistics.mean(latencies),
                "median_ms": statistics.median(latencies),
                "stdev_ms": statistics.stdev(latencies) if len(latencies) > 1 else 0,
                "successful_runs": len(latencies),
                "failed_runs": config.num_runs - len(latencies),
            }

            # TTFB stats
            if ttfb_list:
                provider_results["stats"]["ttfb_min_ms"] = min(ttfb_list)
                provider_results["stats"]["ttfb_max_ms"] = max(ttfb_list)
                provider_results["stats"]["ttfb_avg_ms"] = statistics.mean(ttfb_list)
                provider_results["stats"]["ttfb_stdev_ms"] = statistics.stdev(ttfb_list) if len(ttfb_list) > 1 else 0
        else:
            provider_results["stats"] = {
                "successful_runs": 0,
                "failed_runs": config.num_runs,
            }

        results["providers"][provider_name] = provider_results

    return results


def print_summary(results: dict):
    """Print a formatted summary of the benchmark results."""

    print("\n")
    print("="*70)
    print("BENCHMARK SUMMARY (Streaming Mode)")
    print("="*70)
    print(f"\nText: \"{results['text'][:50]}...\"" if len(results['text']) > 50 else f"\nText: \"{results['text']}\"")
    print(f"Text length: {results['text_length']} characters")
    print(f"Runs per provider: {config.num_runs}")

    print("\n" + "-"*85)
    print(f"{'Provider':<15} {'Avg TTFB':<12} {'Avg Total':<12} {'Min TTFB':<12} {'Min Total':<12} {'Success'}")
    print("-"*85)

    for provider_name, provider_data in results["providers"].items():
        stats = provider_data.get("stats", {})

        if stats.get("successful_runs", 0) > 0:
            ttfb_avg = stats.get('ttfb_avg_ms', 0)
            ttfb_min = stats.get('ttfb_min_ms', 0)
            print(
                f"{provider_name:<15} "
                f"{ttfb_avg:<12.0f} "
                f"{stats['avg_ms']:<12.0f} "
                f"{ttfb_min:<12.0f} "
                f"{stats['min_ms']:<12.0f} "
                f"{stats['successful_runs']}/{config.num_runs}"
            )
        else:
            print(f"{provider_name:<15} {'FAILED':<12} {'-':<12} {'-':<12} {'-':<12} 0/{config.num_runs}")

    print("-"*85)

    # Build scoreboard
    valid_providers = [
        (name, data["stats"])
        for name, data in results["providers"].items()
        if data.get("stats", {}).get("successful_runs", 0) > 0
    ]

    if valid_providers:
        # Sort by TTFB (most important for voice agents)
        providers_with_ttfb = [(n, s) for n, s in valid_providers if s.get("ttfb_avg_ms")]
        sorted_by_ttfb = sorted(providers_with_ttfb, key=lambda x: x[1]["ttfb_avg_ms"]) if providers_with_ttfb else []

        # Sort by average total latency
        sorted_by_avg = sorted(valid_providers, key=lambda x: x[1]["avg_ms"])

        # Sort by best TTFB
        sorted_by_best_ttfb = sorted(providers_with_ttfb, key=lambda x: x[1]["ttfb_min_ms"]) if providers_with_ttfb else []

        # Sort by best total latency
        sorted_by_min = sorted(valid_providers, key=lambda x: x[1]["min_ms"])

        # Sort by consistency (lowest std dev on TTFB)
        sorted_by_consistency = sorted(
            [(n, s) for n, s in providers_with_ttfb if s.get("ttfb_stdev_ms") is not None],
            key=lambda x: x[1]["ttfb_stdev_ms"]
        ) if providers_with_ttfb else []

        medals = ["🥇", "🥈", "🥉"]

        print("\n" + "="*70)
        print("🏆 SCOREBOARD")
        print("="*70)

        # TTFB Ranking (MOST IMPORTANT)
        if sorted_by_ttfb:
            print("\n⚡ AVERAGE TTFB - Time to First Byte (most important for voice agents)")
            print("-"*55)
            for i, (name, stats) in enumerate(sorted_by_ttfb):
                medal = medals[i] if i < 3 else "  "
                diff = ""
                if i > 0:
                    diff_ms = stats["ttfb_avg_ms"] - sorted_by_ttfb[0][1]["ttfb_avg_ms"]
                    diff = f"(+{diff_ms:.0f}ms)"
                print(f"  {medal} {i+1}. {name:<15} {stats['ttfb_avg_ms']:>6.0f} ms  {diff}")

        # Best single TTFB
        if sorted_by_best_ttfb:
            print("\n🚀 BEST TTFB (lowest single measurement)")
            print("-"*55)
            for i, (name, stats) in enumerate(sorted_by_best_ttfb):
                medal = medals[i] if i < 3 else "  "
                diff = ""
                if i > 0:
                    diff_ms = stats["ttfb_min_ms"] - sorted_by_best_ttfb[0][1]["ttfb_min_ms"]
                    diff = f"(+{diff_ms:.0f}ms)"
                print(f"  {medal} {i+1}. {name:<15} {stats['ttfb_min_ms']:>6.0f} ms  {diff}")

        # Total Latency Ranking
        print("\n📊 AVERAGE TOTAL LATENCY (full audio generation)")
        print("-"*55)
        for i, (name, stats) in enumerate(sorted_by_avg):
            medal = medals[i] if i < 3 else "  "
            diff = ""
            if i > 0:
                diff_ms = stats["avg_ms"] - sorted_by_avg[0][1]["avg_ms"]
                diff = f"(+{diff_ms:.0f}ms)"
            print(f"  {medal} {i+1}. {name:<15} {stats['avg_ms']:>6.0f} ms  {diff}")

        # Consistency Ranking
        if sorted_by_consistency:
            print("\n🎯 TTFB CONSISTENCY (lowest standard deviation)")
            print("-"*55)
            for i, (name, stats) in enumerate(sorted_by_consistency):
                medal = medals[i] if i < 3 else "  "
                print(f"  {medal} {i+1}. {name:<15} σ = {stats['ttfb_stdev_ms']:>5.0f} ms")

        # Overall Winner (based on TTFB since that's what matters for voice)
        print("\n" + "="*70)
        if sorted_by_ttfb:
            winner = sorted_by_ttfb[0]
            print(f"🏆 WINNER (Best TTFB): {winner[0]}")
            print(f"   Avg TTFB: {winner[1]['ttfb_avg_ms']:.0f}ms | Best TTFB: {winner[1]['ttfb_min_ms']:.0f}ms | Total Avg: {winner[1]['avg_ms']:.0f}ms")
        else:
            winner = sorted_by_avg[0]
            print(f"🏆 WINNER: {winner[0]}")
            print(f"   Average: {winner[1]['avg_ms']:.0f}ms | Best: {winner[1]['min_ms']:.0f}ms")
        print("="*70)


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    # The text to synthesize
    TEST_TEXT = """
    Great to hear from you! Today our topic is shopping. 
    We’ll chat about it and practice some useful words together, like "stock", "purchase", brand, and others. 
    It’s going to be fun! 
    So, what do you usually like to buy when you go shopping? 
    Maybe try to include words like “clothes” or “item” in your answer.
    """.strip().replace("\n", " ")

    print("\n" + "="*70)
    print("TTS LATENCY BENCHMARK")
    print("="*70)
    print("\nConfiguration:")
    print(f"  - ElevenLabs Voice ID: {config.elevenlabs_voice_id}")
    print(f"  - ElevenLabs Model: {config.elevenlabs_model_id}")
    print(f"  - ElevenLabs Format: {config.elevenlabs_output_format}")
    print(f"  - Cartesia Voice ID: {config.cartesia_voice_id}")
    print(f"  - Cartesia Model: {config.cartesia_model_id}")
    print(f"  - Cartesia Format: {config.cartesia_output_format}")
    print(f"  - Resemble Voice UUID: {config.resemble_voice_uuid}")
    print(f"  - Number of runs: {config.num_runs}")
    print(f"  - Output directory: {config.output_dir}")

    # Run benchmark
    results = run_benchmark(TEST_TEXT)

    # Print summary
    print_summary(results)

    print(f"\n📁 Audio files saved to: {os.path.abspath(config.output_dir)}/")
    print("\nDone!")