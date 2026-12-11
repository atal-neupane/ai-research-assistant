def test_import():
    import ai_research_assistant  # noqa: F401


def test_public_package_main():
    from ai_research_assistant import main

    assert callable(main)
