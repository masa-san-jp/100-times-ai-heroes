"""明示的に選択した OpenAI 互換サーバのモデル確認とテキスト生成。"""

import os
from pathlib import Path
from urllib.parse import urlsplit


def configured_provider(root: Path) -> str:
    """セットアップ時はまだ python-dotenv がないので、対象の設定だけ読む。"""
    value = os.getenv("LLM_PROVIDER")
    env = root / ".env"
    if value is None and env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            key, sep, raw = line.partition("=")
            if sep and key.strip() == "LLM_PROVIDER":
                value = raw.strip().strip('"').strip("'")
                break
    return (value or "ollama").strip().lower()


def checked_client(model: str):
    """生成前にモデルを確認する。接続できなくても別の送信先へ切り替えない。"""
    base = os.getenv("OPENAI_BASE_URL", "").strip().rstrip("/")
    url = urlsplit(base)
    local = url.hostname in {"localhost", "127.0.0.1", "::1"}
    if (not url.hostname or url.username is not None or url.query or url.fragment
            or not (url.scheme == "https" or (local and url.scheme == "http"))):
        raise ValueError("OPENAI_BASE_URL に HTTPS または localhost の API URL を指定してください。")
    if not model.strip():
        raise ValueError("OPENAI_MODEL または --model を指定してください。")

    try:
        from openai import OpenAI
        from httpx import Client
    except ImportError as exc:
        raise ValueError("pip install -r requirements-cloud.txt を実行してください。") from exc

    # 既存の OpenAI 用キーを別のサーバへ転送しない。
    client = OpenAI(
        api_key=os.getenv("OPENAI_COMPAT_API_KEY") or "local",
        base_url=base, timeout=120, max_retries=0,
        http_client=Client(follow_redirects=False, trust_env=not local),
    )
    # SDK は引数が None でも OpenAI 用の環境変数を読むため、送信前に外す。
    client.organization = None
    client.project = None
    try:
        models = client.models.list().data
    except Exception as exc:
        client.close()
        raise ValueError("/models の取得に失敗しました。接続先と認証設定を確認してください。") from exc
    if not any(entry.id == model for entry in models):
        client.close()
        raise ValueError("OPENAI_MODEL または --model に /models にあるモデルを指定してください。")
    return client


class CompatibleInference:
    def __init__(self, model: str, system_prompt: str):
        self.model = model
        self.system_prompt = system_prompt
        self.client = checked_client(model)

    def generate(self, prompt: str, max_retries: int = 3) -> str:
        # 応答を失った場合も生成済みの可能性があるので再送しない。
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            max_tokens=2048,
            temperature=0.8,
        )
        content = response.choices[0].message.content if response.choices else None
        if not content or not content.strip():
            raise RuntimeError("OpenAI 互換サーバの応答が空です。")
        return content.strip()


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    try:
        checked_client(os.getenv("OPENAI_MODEL", "gpt-4o-mini")).close()
    except ValueError as exc:
        raise SystemExit(str(exc))
    print("OK: OpenAI 互換サーバでモデルを確認しました。")
