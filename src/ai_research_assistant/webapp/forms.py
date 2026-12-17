"""Forms for querying papers and editing the paper manifest."""

from django import forms
from django.core.validators import RegexValidator


class QueryForm(forms.Form):
    question = forms.CharField(
        label="Your research question",
        max_length=2000,
        widget=forms.Textarea(
            attrs={
                "rows": 4,
                "placeholder": "e.g. Which methods report results on Tanks and Temples?",
            }
        ),
    )
    paper_id = forms.CharField(
        label="Paper ID",
        required=False,
        max_length=100,
        widget=forms.TextInput(attrs={"placeholder": "Any paper"}),
    )
    section = forms.CharField(
        label="Section",
        required=False,
        max_length=200,
        widget=forms.TextInput(attrs={"placeholder": "Any section"}),
    )
    year = forms.IntegerField(
        label="Year", required=False, min_value=1900, max_value=2200
    )
    k = forms.IntegerField(label="Passages", initial=5, min_value=1, max_value=20)


class ManifestForm(forms.Form):
    arxiv_id = forms.CharField(
        label="arXiv ID",
        max_length=100,
        validators=[
            RegexValidator(
                regex=r"^(?:\d{4}\.\d{4,5}|[\w.-]+/\d{7})(?:v\d+)?$",
                message="Enter a valid arXiv ID.",
            )
        ],
    )
    title = forms.CharField(label="Title", max_length=500)
    date = forms.CharField(label="Year / date", max_length=40)
    venue = forms.CharField(label="Venue", max_length=200, required=False)
    category = forms.CharField(label="Category", max_length=200, required=False)
    code_url = forms.CharField(label="Code URL", max_length=500, required=False)
    is_thesis_baseline = forms.ChoiceField(
        label="Thesis baseline",
        choices=(("yes", "Yes"), ("no", "No")),
    )
    status = forms.CharField(label="Status", max_length=100, required=False)
