"""Views for the research assistant dashboard."""

import csv

from django.http import Http404, HttpRequest, HttpResponse
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST

from ai_research_assistant.cli import ask_question
from ai_research_assistant.config import Settings
from ai_research_assistant.ingestion.indexing import (
    PaperIngestionError,
    index_paper,
)
from ai_research_assistant.webapp.forms import ManifestForm, QueryForm
from ai_research_assistant.webapp.manifest import (
    ManifestRowNotFound,
    add_manifest_row,
    delete_manifest_row,
    load_manifest,
    update_manifest_row,
)

NOTICES = {
    "added": "Paper added and indexed successfully.",
    "updated": "Manifest changes saved.",
    "deleted": "Paper removed from the manifest.",
}


def _manifest_context() -> dict[str, object]:
    manifest_error = None
    headers: list[str] = []
    papers: list[dict[str, str]] = []
    try:
        headers, papers = load_manifest()
    except (OSError, csv.Error, ValueError) as error:
        manifest_error = str(error)
    return {
        "headers": headers,
        "papers": papers,
        "manifest_error": manifest_error,
        "indexed_count": sum(
            paper.get("status", "").lower() == "indexed" for paper in papers
        ),
    }


def dashboard(request: HttpRequest) -> HttpResponse:
    """Show the research workspace overview."""
    return render(
        request,
        "webapp/dashboard.html",
        {
            **_manifest_context(),
            "selected_page": "overview",
            "notice": NOTICES.get(request.GET.get("notice", "")),
        },
    )


def papers(
    request: HttpRequest,
    *,
    error: str | None = None,
    status: int = 200,
) -> HttpResponse:
    """Show the paper manifest and its add-paper action."""
    return render(
        request,
        "webapp/papers.html",
        {
            **_manifest_context(),
            "selected_page": "papers",
            "notice": NOTICES.get(request.GET.get("notice", "")),
            "error": error,
        },
        status=status,
    )


def ask_page(
    request: HttpRequest,
    *,
    query_form: QueryForm | None = None,
    answer=None,
    query_error: str | None = None,
) -> HttpResponse:
    """Show the research question form and any grounded response."""
    return render(
        request,
        "webapp/ask.html",
        {
            "query_form": query_form or QueryForm(),
            "answer": answer,
            "query_error": query_error,
            "selected_page": "ask",
        },
    )


@require_POST
def query(request: HttpRequest) -> HttpResponse:
    """Answer a question using the existing grounded retrieval pipeline."""
    form = QueryForm(request.POST)
    if not form.is_valid():
        return ask_page(request, query_form=form)

    values = form.cleaned_data
    try:
        answer = ask_question(
            values["question"],
            Settings.from_env(),
            k=values["k"],
            paper_id=values["paper_id"] or None,
            section=values["section"] or None,
            year=values["year"],
        )
    except (RuntimeError, ValueError) as error:
        return ask_page(
            request,
            query_form=form,
            query_error=str(error),
        )

    return ask_page(
        request,
        query_form=QueryForm(initial={"question": values["question"]}),
        answer=answer,
    )


def manifest_add(request: HttpRequest) -> HttpResponse:
    """Display and process the form for adding a paper."""
    form = ManifestForm(request.POST or None)
    if request.method == "POST":
        if form.is_valid():
            values = form.cleaned_data.copy()
            values["status"] = "indexing"
            try:
                row_index = add_manifest_row(values)
            except (OSError, csv.Error, ValueError) as error:
                return _manifest_form(request, form, "Add paper", str(error), 500)

            try:
                index_paper(
                    values["arxiv_id"],
                    values["title"],
                    values["date"],
                )
                values["status"] = "indexed"
                update_manifest_row(row_index, values)
            except PaperIngestionError as error:
                values["status"] = "indexing failed"
                try:
                    update_manifest_row(row_index, values)
                except (OSError, csv.Error, ValueError) as status_error:
                    error = PaperIngestionError(
                        f"{error} The manifest status could not be updated: "
                        f"{status_error}"
                    )
                return papers(request, error=str(error), status=502)
            except (OSError, csv.Error, ValueError) as error:
                return papers(
                    request,
                    error=f"Paper was indexed, but its manifest status could not "
                    f"be updated: {error}",
                    status=500,
                )
            return redirect("/?notice=added")
        return _manifest_form(request, form, "Add paper", status=400)
    return _manifest_form(request, form, "Add paper")


def manifest_edit(request: HttpRequest, row_index: int) -> HttpResponse:
    """Display and process the form for updating a paper."""
    try:
        _, papers = load_manifest()
        paper = papers[row_index]
    except IndexError as error:
        raise Http404("Paper not found.") from error
    except (OSError, csv.Error, ValueError) as error:
        return _manifest_form(request, ManifestForm(), "Edit paper", str(error), 500)

    form = ManifestForm(request.POST or None, initial=paper)
    if request.method == "POST":
        if form.is_valid():
            try:
                update_manifest_row(row_index, form.cleaned_data)
            except ManifestRowNotFound as error:
                raise Http404("Paper not found.") from error
            except (OSError, csv.Error, ValueError) as error:
                return _manifest_form(request, form, "Edit paper", str(error), 500)
            return redirect("/?notice=updated")
        return _manifest_form(request, form, "Edit paper", status=400)
    return _manifest_form(request, form, "Edit paper")


@require_POST
def manifest_delete(request: HttpRequest, row_index: int) -> HttpResponse:
    """Delete a paper from the manifest."""
    try:
        delete_manifest_row(row_index)
    except ManifestRowNotFound as error:
        raise Http404("Paper not found.") from error
    except (OSError, csv.Error, ValueError) as error:
        return papers(request, error=f"Could not update manifest: {error}")
    return redirect("/?notice=deleted")


def _manifest_form(
    request: HttpRequest,
    form: ManifestForm,
    title: str,
    error: str | None = None,
    status: int = 200,
) -> HttpResponse:
    return render(
        request,
        "webapp/manifest_form.html",
        {
            "form": form,
            "title": title,
            "error": error,
            "selected_page": "papers",
        },
        status=status,
    )
