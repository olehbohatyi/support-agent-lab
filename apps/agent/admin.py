from django.contrib import admin

from apps.agent.models import AgentRun, AgentStep, ToolInvocation


class AgentStepInline(admin.TabularInline):
    model = AgentStep
    fields = ["index", "kind", "latency_ms", "input_tokens", "output_tokens", "payload"]
    readonly_fields = fields
    extra = 0
    can_delete = False


@admin.register(AgentRun)
class AgentRunAdmin(admin.ModelAdmin):
    """Read-only trace viewer: a run is a record of what happened, not something to edit."""

    list_display = ["id", "tenant", "conversation", "stop_reason", "llm_calls", "total_tokens", "cost_usd"]
    list_filter = ["stop_reason", "tenant"]
    search_fields = ["request_id"]
    inlines = [AgentStepInline]

    def has_change_permission(self, request, obj=None) -> bool:  # type: ignore[no-untyped-def]
        return False

    def has_add_permission(self, request) -> bool:  # type: ignore[no-untyped-def]
        return False


@admin.register(ToolInvocation)
class ToolInvocationAdmin(admin.ModelAdmin):
    list_display = ["id", "tenant", "conversation", "tool_name", "created_at"]
    list_filter = ["tool_name", "tenant"]
