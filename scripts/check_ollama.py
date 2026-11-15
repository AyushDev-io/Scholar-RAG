import requests
import psutil
import shutil

print("=== Ollama Environment Check ===")
ollama_bin = shutil.which("ollama")
print(f"Ollama CLI on PATH: {ollama_bin}")

url = "http://localhost:11434"
try:
    resp = requests.get(f"{url}/api/tags", timeout=3)
    print(f"Ollama daemon status: REACHABLE (HTTP {resp.status_code})")
    models = resp.json().get("models", [])
    print(f"Installed models count: {len(models)}")
    for m in models:
        print(f"  - {m.get('name')} (size: {m.get('size', 0) / (1024**3):.2f} GB)")
    qwen_present = any("qwen2.5:3b" in m.get("name", "") for m in models)
    print(f"Is 'qwen2.5:3b' available: {qwen_present}")
except Exception as e:
    print(f"Ollama daemon status: NOT REACHABLE ({e})")

print("\n=== System Resources ===")
print(f"CPU Physical Cores: {psutil.cpu_count(logical=False)}")
print(f"CPU Logical Cores: {psutil.cpu_count(logical=True)}")
mem = psutil.virtual_memory()
print(f"Total RAM: {mem.total / (1024**3):.2f} GB")
print(f"Available RAM: {mem.available / (1024**3):.2f} GB")
print(f"RAM Usage: {mem.percent}%")

