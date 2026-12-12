"""Checks that Docker uses runtime secrets and keeps models in the image."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def read(name):
    return (ROOT / name).read_text(encoding="utf-8")

def test_no_secret_or_env_file_dependency():
    for name in ("Dockerfile", "docker-compose.yml", "src/config.py", "requirements.txt"):
        text = read(name)
        assert "AIza" not in text
    compose = read("docker-compose.yml")
    assert "env_file" not in compose
    assert "GEMINI_API_KEY: ${GEMINI_API_KEY:-}" in compose
    assert "python-dotenv" not in read("requirements.txt")
    assert "load_dotenv" not in read("src/config.py")

def test_env_files_are_excluded():
    assert ".env" in read(".dockerignore")
    assert ".env" in read(".gitignore")
    assert not (ROOT / ".env.example").exists()

def test_compose_uses_service_name_and_health():
    text = read("docker-compose.yml")
    assert "QDRANT_URL: http://qdrant:6333" in text
    assert "service_healthy" in text and "healthcheck" in text
    assert "0.0.0.0" not in text

def test_models_are_baked_into_the_image():
    docker = read("Dockerfile")
    assert "BAAI/bge-small-en-v1.5" in docker and "ARG EMBEDDING_DIM=384" in docker
    assert "docker/download_models.py" in docker and "--server.address=0.0.0.0" in docker
    assert "/opt/models" not in read("docker-compose.yml")
