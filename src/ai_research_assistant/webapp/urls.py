"""URL routes for the research assistant web app."""

from django.urls import include, path

from ai_research_assistant.webapp import views

app_name = "webapp"

app_urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("papers/", views.papers, name="papers"),
    path("ask/", views.ask_page, name="ask"),
    path("query/", views.query, name="query"),
    path("manifest/add/", views.manifest_add, name="manifest_add"),
    path("manifest/<int:row_index>/edit/", views.manifest_edit, name="manifest_edit"),
    path(
        "manifest/<int:row_index>/delete/",
        views.manifest_delete,
        name="manifest_delete",
    ),
]

urlpatterns = [path("", include((app_urlpatterns, app_name), namespace=app_name))]
