"""How fast do Whisper and a local LLM run on this laptop, alone and together?

    python speed_test.py
    python speed_test.py --audio my_recording.wav --llm qwen3:1.7b

Needs Ollama running with the model pulled. The first run downloads the Whisper
models. Without --audio, Windows' built-in voice makes a sample clip.
Results are printed and appended to results.jsonl.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import psutil
import requests

HERE = Path(__file__).parent
SAMPLE_TEXT = (
    "Thanks everyone for joining. The main topic today is the payment service migration. "
    "We moved about sixty percent of traffic last week, and error rates stayed flat. "
    "The open question is whether we cut over the remaining customers before the holiday "
    "freeze, or wait until January. Waiting is safer, but it means running two systems, "
    "and that costs us on call time. Can you walk us through the rollback plan, "
    "and tell us what would make you comfortable going ahead this month?"
)


def make_sample(path):
    script = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        f"$s.SetOutputToWaveFile('{path}'); $s.Speak('{SAMPLE_TEXT}'); $s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)


def time_whisper(model, audio):
    """Seconds of work per second of audio (below 1 = faster than real time)."""
    start = time.perf_counter()
    segments, info = model.transcribe(str(audio), language="en", beam_size=1)
    text = " ".join(s.text.strip() for s in segments)  # the work happens here
    return {"real_time_factor": (time.perf_counter() - start) / info.duration, "text": text}


def time_llm(url, model, max_tokens=100):
    # A unique first line stops Ollama reusing its prompt cache between runs,
    # which would make later runs look faster than they are.
    prompt = (f"Meeting {uuid.uuid4()}\nTranscript: {SAMPLE_TEXT}\n\n"
              "Suggest a professional answer to the last question.")
    start = time.perf_counter()
    first = None
    with requests.post(f"{url}/api/generate", stream=True, timeout=300, json={
        "model": model, "prompt": prompt, "keep_alive": "5m",
        "options": {"num_predict": max_tokens},
    }) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            # Reasoning models send "thinking" text before the answer.
            if first is None and (chunk.get("response") or chunk.get("thinking")):
                first = time.perf_counter() - start
            if chunk.get("done"):
                return {"first_token_s": first,
                        "tokens_per_s": chunk["eval_count"] / (chunk["eval_duration"] / 1e9)}
    raise RuntimeError("Ollama ended the reply early")


def run_together(whisper_job, llm_job):
    """First result of each job, with the other one busy the whole time."""
    results, errors = {}, []
    done = {"whisper": threading.Event(), "llm": threading.Event()}

    def loop(name, other, job):
        try:
            results[name] = job()
            done[name].set()
            while not done[other].is_set():
                job()
        except Exception as e:
            errors.append(e)
        finally:
            done[name].set()

    threads = [threading.Thread(target=loop, args=("whisper", "llm", whisper_job)),
               threading.Thread(target=loop, args=("llm", "whisper", llm_job))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results["whisper"], results["llm"]


def check_ollama(url, model):
    try:
        tags = requests.get(f"{url}/api/tags", timeout=5).json()["models"]
    except requests.RequestException:
        sys.exit("Ollama isn't running. Install it from https://ollama.com, open it, and try again.")
    names = {m["name"] for m in tags}
    if model not in names and f"{model}:latest" not in names:
        sys.exit(f"Model not found. Run: ollama pull {model}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio", type=Path, help="your own recording, ideally 30-60 s")
    parser.add_argument("--whisper", nargs="+", default=["base.en", "small.en"])
    parser.add_argument("--llm", default="llama3.2:3b")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    if args.audio and not args.audio.exists():
        parser.error(f"no such file: {args.audio}")

    check_ollama(args.url, args.llm)
    free = psutil.virtual_memory().available / 1e9
    print(f"Free memory: {free:.1f} GB" + ("  (low: close browsers first)" if free < 5 else ""))

    from faster_whisper import WhisperModel

    with tempfile.TemporaryDirectory() as tmp:
        audio = args.audio or Path(tmp) / "sample.wav"
        if not args.audio:
            make_sample(audio)

        print(f"Loading {args.llm}...")
        requests.post(f"{args.url}/api/generate", json={"model": args.llm, "keep_alive": "5m"},
                      timeout=300).raise_for_status()
        rows = []
        llm_alone = time_llm(args.url, args.llm)
        llm_alone_second = time_llm(args.url, args.llm)
        print("first:", llm_alone["first_token_s"], "second:", llm_alone_second["first_token_s"])
        for name in args.whisper:
            print(f"Loading Whisper {name}...")
            model = WhisperModel(name, device="cpu", compute_type="int8")
            alone = time_whisper(model, audio)
            w_both, l_both = run_together(lambda: time_whisper(model, audio),
                                          lambda: time_llm(args.url, args.llm))
            rows.append((name, alone, w_both, l_both))
            print(f"  heard: {alone['text'][:90]}...")
            del model

    print("\nWhisper: seconds of work per second of audio. Under 1.0 keeps up with live speech.")
    print(f"{'model':<10}{'alone':>8}{'with LLM':>10}")
    for name, alone, w_both, _ in rows:
        print(f"{name:<10}{alone['real_time_factor']:>8.2f}{w_both['real_time_factor']:>10.2f}")
    print(f"\n{args.llm}\n{'':<18}{'first token':>12}{'tokens/s':>10}")
    print(f"{'alone':<18}{llm_alone['first_token_s']:>11.1f}s{llm_alone['tokens_per_s']:>10.1f}")
    for name, _, _, l in rows:
        print(f"{'with ' + name:<18}{l['first_token_s']:>11.1f}s{l['tokens_per_s']:>10.1f}")

    record = {"when": datetime.now().isoformat(timespec="seconds"), "llm": args.llm,
              "free_memory_gb": round(free, 1), "llm_alone": llm_alone,
              "whisper": [{"model": n, "alone": a["real_time_factor"],
                           "with_llm": w["real_time_factor"], "llm_meanwhile": l}
                          for n, a, w, l in rows]}
    with (HERE / "results.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print("\nSaved to results.jsonl")


if __name__ == "__main__":
    main()
