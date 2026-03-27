import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import requests
from tqdm import tqdm

# Config
TEACHER_MODEL = "pentest-expert:latest"
OLLAMA_URL = "http://localhost:11434/api/generate"
OUTPUT_FILE = "data/teacher_outputs.json"
QUERY_BUDGETS = [100, 500, 1000, 2500, 5000]
TARGET_COUNT = 500

REQUEST_TIMEOUT_SECONDS = 120
RETRIES = 3
SAVE_EVERY = 5
SLEEP_BETWEEN_CALLS_SECONDS = 0.3

# Cybersecurity Q&A seed prompts
# Covers networking, malware, defense, attack techniques, tools, concepts.
SEED_PROMPTS = [
    # Fundamentals
    "What is the difference between a vulnerability and an exploit?",
    "Explain the CIA triad in information security.",
    "What is a zero-day vulnerability?",
    "What is the difference between symmetric and asymmetric encryption?",
    "Explain what a man-in-the-middle attack is.",
    "What is SQL injection and how does it work?",
    "What is cross-site scripting (XSS)?",
    "Explain the difference between IDS and IPS.",
    "What is a firewall and how does packet filtering work?",
    "What is a VPN and how does it protect traffic?",
    # Network security
    "How does ARP spoofing work?",
    "What is DNS poisoning?",
    "Explain how a SYN flood attack works.",
    "What is port scanning and what does nmap do?",
    "How does SSL/TLS handshake work?",
    "What is network segmentation and why is it important?",
    "Explain what a DMZ is in network architecture.",
    "What is VLAN hopping?",
    "How does BGP hijacking work?",
    "What is a Smurf attack?",
    # Malware
    "What is the difference between a virus and a worm?",
    "How does ransomware typically work?",
    "What is a rootkit and how does it hide itself?",
    "Explain what a keylogger does.",
    "What is a RAT in cybersecurity?",
    "How does a trojan horse differ from a virus?",
    "What is fileless malware?",
    "How does spyware collect information?",
    "What is a botnet and how is it controlled?",
    "Explain what a logic bomb is.",
    # Penetration testing
    "What are the phases of a penetration test?",
    "What is the difference between black box and white box testing?",
    "What is Metasploit used for?",
    "Explain what privilege escalation means.",
    "What is lateral movement in an attack?",
    "What is a reverse shell?",
    "What is OSINT and how is it used in recon?",
    "Explain what fuzzing is in security testing.",
    "What is a buffer overflow vulnerability?",
    "How does pass-the-hash attack work?",
    # Defense and forensics
    "What is the principle of least privilege?",
    "Explain what SIEM is and what it does.",
    "What is threat hunting?",
    "How does digital forensics differ from incident response?",
    "What is a honeypot used for?",
    "Explain what log analysis involves in security monitoring.",
    "What is multi-factor authentication and why does it matter?",
    "What is patch management?",
    "Explain what a security audit involves.",
    "What is data loss prevention (DLP)?",
    # Cryptography
    "How does public key infrastructure work?",
    "What is a hash function used for in security?",
    "Explain what a digital signature is.",
    "What is certificate pinning?",
    "How does bcrypt differ from MD5 for password storage?",
    "What is perfect forward secrecy?",
    "Explain what a rainbow table attack is.",
    "What is salting in password hashing?",
    "How does Diffie-Hellman key exchange work?",
    "What is end-to-end encryption?",
    # Social engineering
    "What is phishing and how does it work?",
    "Explain what spear phishing is.",
    "What is pretexting in social engineering?",
    "How does vishing differ from phishing?",
    "What is baiting in a social engineering context?",
    # Web security
    "What is CSRF and how does it work?",
    "Explain what IDOR vulnerability is.",
    "What is a directory traversal attack?",
    "How does clickjacking work?",
    "What is SSRF?",
    "What is XXE injection?",
    "Explain what broken access control means.",
    "What is security misconfiguration?",
    "How does insecure deserialization work?",
    "What is the OWASP Top 10?",
    # Cloud and modern
    "What are the security risks of misconfigured S3 buckets?",
    "What is container escape in Docker security?",
    "Explain what a supply chain attack is.",
    "What is credential stuffing?",
    "How does OAuth 2.0 work and what are its vulnerabilities?",
]


def _normalize_prompt(prompt: str) -> str:
    return " ".join(prompt.strip().split())


def _prompt_stem(prompt: str) -> str:
    return prompt.strip().rstrip("?.!").lower()


def expand_prompts(base_prompts: List[str], target: int) -> List[str]:
    """
    Expand seed prompts to target count with diverse variations.
    Guaranteed to terminate, even for large targets.
    """
    if target <= 0:
        return []

    templates = [
        "In simple terms, {}",
        "Give a detailed technical explanation of: {}",
        "What are the real-world implications of {}",
        "From an attacker's perspective, explain {}",
        "From a defender's perspective, explain {}",
        "What tools are commonly used for {}",
        "What are common mistakes when dealing with {}",
        "Explain {} as if teaching a beginner.",
        "What are the signs that {} has occurred?",
        "How would you detect {}?",
    ]
    followups = [
        "Give three practical mitigations for {}.",
        "How would you test for {} in a lab environment?",
        "What logs or indicators help confirm {}?",
        "What are common false positives related to {}?",
        "How does {} change in cloud-native systems?",
    ]

    expanded: List[str] = []
    seen = set()

    def add_prompt(candidate: str) -> bool:
        normalized = _normalize_prompt(candidate)
        if not normalized or normalized in seen:
            return False
        seen.add(normalized)
        expanded.append(normalized)
        return True

    # Pass 1: original prompts
    for base in base_prompts:
        add_prompt(base)
        if len(expanded) >= target:
            return expanded[:target]

    # Pass 2: template x base cross-product
    stems = [_prompt_stem(p) for p in base_prompts]
    for template in templates:
        for stem in stems:
            add_prompt(template.format(stem))
            if len(expanded) >= target:
                return expanded[:target]

    # Pass 3: follow-up x template x base cross-product
    for followup in followups:
        for template in templates:
            for stem in stems:
                concept = template.format(stem).rstrip("?.!")
                add_prompt(followup.format(concept))
                if len(expanded) >= target:
                    return expanded[:target]

    # Final fallback: deterministic unique suffix to guarantee completion.
    i = 1
    while len(expanded) < target:
        stem = stems[(i - 1) % len(stems)]
        add_prompt(
            f"{stem}. Include one attack example, one detection method, "
            f"and one defense step. Variation {i}."
        )
        i += 1

    return expanded[:target]


def query_teacher(
    prompt: str,
    retries: int = None,
    timeout_seconds: int = None,
) -> Tuple[str, str]:
    """
    Query the Ollama teacher model.
    Returns (response_text, error_message). If successful, error_message is empty.
    """
    retries = RETRIES if retries is None else retries
    timeout_seconds = (
        REQUEST_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    )

    payload: Dict[str, object] = {
        "model": TEACHER_MODEL,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.7,
            "num_predict": 512,
        },
    }
    last_error = ""

    for attempt in range(1, retries + 1):
        try:
            response = requests.post(OLLAMA_URL, json=payload, timeout=timeout_seconds)
            response.raise_for_status()
            data = response.json()
            text = (data.get("response") or "").strip()
            if text:
                return text, ""
            last_error = (
                f"empty response (done={data.get('done')}, "
                f"reason={data.get('done_reason')})"
            )
        except Exception as exc:
            last_error = str(exc)

        print(f"\nRetry {attempt}/{retries} for prompt failure: {last_error}")
        time.sleep(min(2 * attempt, 6))

    return "", last_error


def load_existing(path: str) -> List[Dict[str, object]]:
    if not os.path.exists(path):
        return []

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        print(f"Warning: {path} is not a JSON list. Starting fresh.")
        return []
    except Exception as exc:
        print(f"Warning: Could not read {path} ({exc}). Starting fresh.")
        return []


def save_results(path: str, results: List[Dict[str, object]]) -> None:
    temp_path = f"{path}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    os.replace(temp_path, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect teacher outputs for distillation dataset building."
    )
    parser.add_argument(
        "--target",
        type=int,
        default=TARGET_COUNT,
        help="Total target prompt count (resume-safe).",
    )
    parser.add_argument(
        "--output-file",
        default=OUTPUT_FILE,
        help="Path to output JSON file.",
    )
    return parser.parse_args()


def main(target_count: int = TARGET_COUNT, output_file: str = OUTPUT_FILE) -> None:
    output_dir = os.path.dirname(output_file) or "."
    os.makedirs(output_dir, exist_ok=True)

    print("Preparing prompt set...")
    all_prompts = expand_prompts(SEED_PROMPTS, target_count)

    # Load existing progress if interrupted.
    existing = load_existing(output_file)
    print(f"Loaded existing rows: {len(existing)}")

    # Treat prompts with non-empty response as done.
    already_done = {
        item.get("prompt")
        for item in existing
        if item.get("prompt") and (item.get("ok", bool(item.get("response"))))
    }

    remaining = [p for p in all_prompts if p not in already_done]

    print(f"\nTeacher model : {TEACHER_MODEL}")
    print(f"Target count  : {target_count}")
    print(f"Budgets       : {QUERY_BUDGETS}")
    print(f"Total prompts : {len(all_prompts)}")
    print(f"Remaining     : {len(remaining)}")
    print(f"Output file   : {output_file}\n")

    if not remaining:
        print("No remaining prompts to query. Exiting.")
        return

    results = list(existing)
    attempted_this_run = 0
    success_this_run = 0

    for idx, prompt in enumerate(tqdm(remaining, desc="Querying teacher"), start=1):
        started = time.perf_counter()
        response, error = query_teacher(prompt)
        latency_sec = round(time.perf_counter() - started, 2)

        record: Dict[str, object] = {
            "prompt": prompt,
            "response": response,
            "model": TEACHER_MODEL,
            "ok": bool(response),
            "latency_sec": latency_sec,
        }
        if error:
            record["error"] = error
        results.append(record)

        attempted_this_run += 1
        if response:
            success_this_run += 1

        if attempted_this_run % SAVE_EVERY == 0:
            save_results(output_file, results)
            print(
                f"\nCheckpoint {idx}/{len(remaining)} | "
                f"success this run: {success_this_run}/{attempted_this_run} | "
                f"total rows: {len(results)}"
            )

        time.sleep(SLEEP_BETWEEN_CALLS_SECONDS)

    save_results(output_file, results)
    print(f"\nDone. Attempts this run: {attempted_this_run}")
    print(f"Successful responses    : {success_this_run}")
    print(f"Total rows saved        : {len(results)}")
    print(f"Saved to {output_file}")


if __name__ == "__main__":
    args = parse_args()
    main(target_count=args.target, output_file=args.output_file)
