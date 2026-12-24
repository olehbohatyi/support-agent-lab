from django.contrib import admin
from django.http import HttpRequest

from apps.agent.models import AgentRun, AgentStep, ToolInvocation

# Staff admin sees every tenant on purpose (support operators of the platform). Tenant-facing
# access goes through the API (B-06), where every query is scoped with for_tenant().


class ViewOnlyMixin:
    """Records of what happened: viewable, never added, edited or deleted by hand."""

    def has_add_permission(self, request: HttpRequest, obj: object = None) -> bool:
        return False

    def has_change_permission(self, request: HttpRequest, obj: object = None) -> bool:
        return False

    def has_delete_permission(self, request: HttpRequest, obj: object = None) -> bool:
        return False


class AgentStepInline(ViewOnlyMixin, admin.TabularInline):
    model = AgentStep
    readonly_fields = ("index", "kind", "latency_ms", "input_tokens", "output_tokens", "payload")
    fields = readonly_fields
    extra = 0


@admin.register(AgentRun)
class AgentRunAdmin(ViewOnlyMixin, admin.ModelAdmin):
    list_display = ["id", "tenant", "conversation", "stop_reason", "llm_calls", "total_tokens", "cost_usd"]
    list_filter = ["stop_reason", "tenant"]
    search_fields = ["request_id"]
    inlines = [AgentStepInline]


@admin.register(ToolInvocation)
class ToolInvocationAdmin(ViewOnlyMixin, admin.ModelAdmin):
    # Idempotency records: editing one would change what a repeated write replays.
    list_display = ["id", "tenant", "conversation", "tool_name", "created_at"]
    list_filter = ["tool_name", "tenant"]
