"""Build the provider for an AgentConfig. Switching provider is one field: ``AgentConfig.provider``."""

from __future__ import annotations

from apps.agent.llm.base import CompletionConfig, LLMProvider
from apps.agent.llm.fake import FakeProvider
from apps.agent.llm.retry import RetryingProvider, RetryPolicy
from apps.tenants.models import AgentConfig

DEFAULT_MODELS: dict[str, str] = {
    AgentConfig.Provider.FAKE: "fake-model",
    AgentConfig.Provider.ANTHROPIC: "claude-opus-5-5",
    AgentConfig.Provider.CLAUDE_CLI: "claude-opus-5-5",
}


class UnknownProviderError(ValueError):
    pass


def build_provider(config: AgentConfig, *, retry_policy: RetryPolicy | None = None) -> LLMProvider:
    return provider_by_name(config.provider, retry_policy=retry_policy)


def provider_by_name(name: str, *, retry_policy: RetryPolicy | None = None) -> LLMProvider:
    """A provider without an AgentConfig: the eval judge (B-11) is configured on its own."""
    match name:
        case AgentConfig.Provider.FAKE:
            inner: LLMProvider = FakeProvider()
        case AgentConfig.Provider.ANTHROPIC:
            # Imported lazily so tests and the fake path never construct an SDK client.
            from apps.agent.llm.anthropic import AnthropicProvider

            inner = AnthropicProvider.from_settings()
        case AgentConfig.Provider.CLAUDE_CLI:
            from apps.agent.llm.claude_cli import ClaudeCliProvider

            inner = ClaudeCliProvider.from_settings()
        case other:
            raise UnknownProviderError(f"unknown LLM provider {other!r}")
    return RetryingProvider(inner, policy=retry_policy or RetryPolicy())


def completion_config(config: AgentConfig) -> CompletionConfig:
    if config.provider not in DEFAULT_MODELS:
        raise UnknownProviderError(f"unknown LLM provider {config.provider!r}")
    return CompletionConfig(
        model=config.model or DEFAULT_MODELS[config.provider],
        system=config.system_prompt,
    )
