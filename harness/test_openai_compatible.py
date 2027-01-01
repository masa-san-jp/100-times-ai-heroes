"""互換サーバへの入力と送信回数を外部サービスなしで検証する。"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ollama_hero_gen as app
import run_local
import setup_local


@pytest.fixture
def compatible(monkeypatch):
    monkeypatch.setattr(app, "load_dotenv", lambda: None)
    monkeypatch.setenv("LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("OPENAI_MODEL", "local/model")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1/")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    monkeypatch.delenv("OPENAI_COMPAT_API_KEY", raising=False)
    client = Mock()
    client.models.list.return_value.data = [SimpleNamespace(id="local/model")]
    factory = Mock(return_value=client)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=factory))
    yield factory
    if factory.called:
        factory.call_args.kwargs["http_client"].close()


def test_compatible_chat(compatible):
    client = compatible.return_value
    chat = client.chat.completions.create
    chat.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content="答え"))]
    generator = app.create_text_generator(app.Config.from_env())
    prompt = " 長文と絵文字🌍\n" * 256
    assert generator.generate(prompt) == "答え"
    assert compatible.call_args.kwargs["api_key"] == "local"
    assert compatible.call_args.kwargs["base_url"] == "http://127.0.0.1:8000/v1"
    assert compatible.call_args.kwargs["max_retries"] == 0
    client.models.list.assert_called_once_with()
    chat.assert_called_once_with(
        model="local/model",
        messages=[
            {"role": "system", "content": app.OllamaInference.SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.8, max_tokens=2048,
    )
    client.responses.create.assert_not_called()


def test_missing_model_stops_before_generation(compatible):
    client = compatible.return_value
    client.models.list.return_value.data = []
    with pytest.raises(ValueError, match="OPENAI_MODEL"):
        app.create_text_generator(app.Config.from_env())
    client.chat.completions.create.assert_not_called()


def test_chat_failure_is_not_replayed(compatible):
    chat = compatible.return_value.chat.completions.create
    chat.side_effect = TimeoutError("timeout")
    with pytest.raises(TimeoutError):
        app.create_text_generator(app.Config.from_env()).generate("質問")
    assert chat.call_count == 1


def test_empty_completion_is_not_a_character(compatible):
    chat = compatible.return_value.chat.completions.create
    chat.return_value.choices = []
    with pytest.raises(RuntimeError, match="空"):
        app.create_text_generator(app.Config.from_env()).generate("質問")
    assert chat.call_count == 1


@pytest.mark.parametrize("url", ["", "http://example.org/v1", "https://example.org/?key=value"])
def test_invalid_endpoint_does_not_contact_a_default(compatible, monkeypatch, url):
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    with pytest.raises(ValueError, match="OPENAI_BASE_URL"):
        app.create_text_generator(app.Config.from_env())
    compatible.assert_not_called()


def test_setup_and_run_without_ollama(compatible, monkeypatch, capsys):
    assert setup_local.main(["--dry-run", "--skip-images"]) == 0
    log = capsys.readouterr().out
    assert "requirements-cloud.txt" in log
    assert "compatible_llm" in log
    monkeypatch.setattr(run_local, "_start_ollama", lambda: pytest.fail("Ollama"))
    run = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(run_local.subprocess, "run", run)
    assert run_local.main(["--iterations", "1"]) == 0
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert run_local.main(["--provider=openai-compatible", "--model", "other"]) == 0
    assert run.call_count == 2
    monkeypatch.setenv("LLM_PROVIDER", "openai-compatible")
    assert run_local._selected_provider(["--provider", "ollama"]) == "ollama"


def test_cli_to_local_server(tmp_path, monkeypatch):
    """追加依存を導入した環境では SDK、HTTP、CSV 保存まで通す。"""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    pytest.importorskip("openai")
    calls = []
    account_headers = []
    answers = iter(["Concept", "Test Name", "プロフィール", "私は進む。", "Ability", "Wish", "Role", "172"])

    class Server(BaseHTTPRequestHandler):
        def reply(self, payload):
            account_headers.extend(
                name for name in ("OpenAI-Organization", "OpenAI-Project") if name in self.headers
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def do_GET(self):
            calls.append((self.path, self.headers["Authorization"], None))
            self.reply({"object": "list", "data": [{"id": "served-model", "object": "model"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers["Authorization"], body))
            self.reply({"choices": [{"message": {"role": "assistant", "content": next(answers)}}]})

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GENERATE_IMAGES", "false")
    monkeypatch.setenv("MEMORY_GUARD_ENABLED", "false")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OPENAI_MODEL", "ignored")
    monkeypatch.setenv("OPENAI_COMPAT_API_KEY", "test-only")
    monkeypatch.setenv("OPENAI_ORG_ID", "other-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "other-project")
    monkeypatch.setattr(app, "load_dotenv", lambda: None)
    with HTTPServer(("127.0.0.1", 0), Server) as server:
        monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1/")
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            assert app.main(provider="openai-compatible", model="served-model", iterations=1) == 0
        finally:
            server.shutdown()
            thread.join()

    assert [path for path, _, _ in calls] == ["/v1/models"] + ["/v1/chat/completions"] * 8
    assert account_headers == []
    assert all(auth == "Bearer test-only" for _, auth, _ in calls)
    assert all(body["model"] == "served-model" for _, _, body in calls[1:])
    assert "Test Name" in next(tmp_path.rglob("output.csv")).read_text(encoding="utf-8")
