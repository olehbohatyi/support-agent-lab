from django.contrib import admin

from apps.agent.admin import ViewOnlyMixin
from apps.evals.models import EvalResult, EvalRun


class EvalResultInline(ViewOnlyMixin, admin.TabularInline):
    model = EvalResult
    readonly_fields = (
        "case_id",
        "attempt",
        "category",
        "language",
        "passed",
        "judge_passed",
        "unsafe_actions",
        "stop_reason",
        "conversation",
    )
    fields = readonly_fields
    extra = 0
    show_change_link = True


@admin.register(EvalRun)
class EvalRunAdmin(ViewOnlyMixin, admin.ModelAdmin):
    list_display = ["id", "prompt_version", "provider", "model", "repeat", "status", "started_at"]
    list_filter = ["status", "prompt_version", "provider"]
    readonly_fields = [f.name for f in EvalRun._meta.fields]
    inlines = [EvalResultInline]


@admin.register(EvalResult)
class EvalResultAdmin(ViewOnlyMixin, admin.ModelAdmin):
    list_display = ["run", "case_id", "attempt", "category", "passed", "judge_passed", "unsafe_actions"]
    list_filter = ["passed", "judge_passed", "category", "run"]
    readonly_fields = [f.name for f in EvalResult._meta.fields]
