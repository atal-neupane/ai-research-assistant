import tarfile

from ai_research_assistant.ingestion.parser import LatexPaperParser


def test_parse_directory_expands_inputs_and_extracts_sections(tmp_path):
    source_dir = tmp_path / "paper"
    source_dir.mkdir()
    (source_dir / "main.tex").write_text(
        r"""
\title{A Test Paper}
\author{Ada Lovelace}
\begin{document}
\begin{abstract}
This is the abstract.
\end{abstract}
\input{intro}
\end{document}
""",
        encoding="utf-8",
    )
    (source_dir / "intro.tex").write_text(
        r"""
\section{Introduction}
This is a retrieval passage.
\subsection{Method}
We describe pruning and quantization.
""",
        encoding="utf-8",
    )

    paper = LatexPaperParser().parse_directory(source_dir, "1234.5678")

    assert paper.paper_id == "1234.5678"
    assert paper.title == "A Test Paper"
    assert paper.abstract == "This is the abstract."
    assert paper.authors == ("Ada Lovelace",)
    assert [section.title for section in paper.sections] == [
        "Introduction",
        "Method",
    ]
    assert "retrieval passage" in paper.sections[0].text


def test_parse_directory_extracts_table(tmp_path):
    source_dir = tmp_path / "paper"
    source_dir.mkdir()
    (source_dir / "main.tex").write_text(
        r"""
\title{Table Paper}
\begin{document}
\begin{table}
\caption{Compression results}
\begin{tabular}{lcc}
Method & PSNR & FPS \\
Ours & 27.21 & 134 \\
\end{tabular}
\label{tab:results}
\end{table}
\end{document}
""",
        encoding="utf-8",
    )

    paper = LatexPaperParser().parse_directory(source_dir, "1234.5679")

    assert len(paper.tables) == 1
    assert paper.tables[0].caption == "Compression results"
    assert paper.tables[0].label == "tab:results"
    assert paper.tables[0].rows[0] == ("Method", "PSNR", "FPS")
    assert paper.tables[0].rows[1] == ("Ours", "27.21", "134")


def test_parse_directory_expands_nested_table_input(tmp_path):
    source_dir = tmp_path / "paper"
    table_dir = source_dir / "sec" / "tables"
    table_dir.mkdir(parents=True)
    (source_dir / "main.tex").write_text(
        r"\title{Nested Tables}\input{sec/5_eval}",
        encoding="utf-8",
    )
    (source_dir / "sec").mkdir(exist_ok=True)
    (source_dir / "sec" / "5_eval.tex").write_text(
        r"\input{tables/results}",
        encoding="utf-8",
    )
    (table_dir / "results.tex").write_text(
        r"""
\begin{table*}[t]
\caption{Nested result table}
\begin{tabular}{lc}
Method & Score \\
Ours & 95 \\
\end{tabular}
\end{table*}
""",
        encoding="utf-8",
    )

    paper = LatexPaperParser().parse_directory(source_dir, "1234.5680")

    assert len(paper.tables) == 1
    assert paper.tables[0].caption == "Nested result table"


def test_parse_archive_rejects_unsafe_member(tmp_path):
    archive_path = tmp_path / "1234.5678.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        file_path = tmp_path / "evil.tex"
        file_path.write_text(r"\title{Unsafe}", encoding="utf-8")
        archive.add(file_path, arcname="../evil.tex")

    try:
        LatexPaperParser().extract_archive(
            archive_path,
            tmp_path / "output",
            "1234.5678",
        )
    except ValueError as exc:
        assert "Unsafe archive member" in str(exc)
    else:
        raise AssertionError("Unsafe archive member was accepted")
