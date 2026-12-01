# Where the passages come from

Every passage is in the public domain or under a permissive licence. The first three were downloaded anonymously on 2026-11-30, and the three comparison passages on 2026-12-01.

| Passage | Tokens | Work | Licence | SHA-256 of the passage |
|---|---|---|---|---|
| `layer_parity.txt` | 339 | Abraham Lincoln, Gettysburg Address (1863), the Bliss copy | Public domain | `809838efd41698422636fb2df8bebe2a7e8c29a3baf109b3bdceed6812266903` |
| `perplexity_short.txt` | 1,074 | Charles Darwin, *On the Origin of Species* (1859), Introduction | Public domain | `3e26a5ea722a381a3246ec8787333c09526632a1e3ca050fb0b668c0e55d380d` |
| `perplexity_long.txt` | 12,529 | Henry David Thoreau, *Walden* (1854), "Economy" | Public domain | `c43a0769418e838d6ad6b22ea34bc80c4a21debfed9b945c6e68bc4d32167bf5` |
| `code.txt` | 1,624 | CPython `v3.12.0`, `Lib/sched.py` | PSF-2.0 | `edfb309483d7cb05e06ad86d1fdeb819629f71402dc6710a1bec36c7afcaac50` |
| `mathematics.txt` | 1,739 | Michael Wallner, *On the critical exponents of generalized ballot sequences in three dimensions and large tandem walks* (2021), arXiv:2105.12155v1, Section 1 | CC BY 4.0 | `e77655746b40581882960dd154167c5fd31c79cb4d4fd87b55da08334ede11a6` |
| `non_english.txt` | 1,656 | Akutagawa Ryūnosuke (芥川龍之介), *Rashōmon* (羅生門, 1915), opening | Public domain | `4c0a2c3a7058695369371c1ced4e68b1076af146524843b2a4c3562e5320b243` |

Tokens are counted with the pinned checkpoint's tokenizer.

## Perplexity passages

Project Gutenberg's plain-text files, from its mirror at pglaf.org (the main site was down for maintenance):

| Passage | File | SHA-256 of the download |
|---|---|---|
| short | <https://gutenberg.pglaf.org/1/2/2/1228/1228-0.txt> (ebook 1228) | `ff6f6f4d08831ae2bcf583e7559799243f1672c82457db1c176ee06af08779ff` |
| long | <https://gutenberg.pglaf.org/2/0/205/205-0.txt> (ebook 205) | `57720f6886eefdc9eacf8d1a492cb38287ca6d6b2fb11c440bcfd9eaa593ded9` |

Each passage is the whole paragraphs from the chapter's heading (`INTRODUCTION.` after the table of contents, and `Economy` on a line of its own) until it holds at least 1,000 tokens (short) or 12,000 (long). The hard-wrapped lines of a paragraph are joined with a space. Indented blocks, which are verse, keep their lines. Paragraphs are separated by a blank line. Nothing else is changed, so the original spellings and the `_italics_` marks remain.

## Layer-parity passage

#10 added it without a source. It was checked against:

- [Wikisource, "Gettysburg Address (Bliss copy)"](https://en.wikisource.org/wiki/Gettysburg_Address_(Bliss_copy)), revision 11920247, transcribed from scans of the manuscript. The only difference is that Wikisource has a comma in "brought forth, on this continent".
- [The scan of the manuscript's first page](https://commons.wikimedia.org/wiki/File:Blisscopy-1.jpg), which has no comma there.

The manuscript settles it, so the passage is unchanged. The measurements taken on it still apply.

## Comparison passages

Added for #21 (under #14), downloaded anonymously on 2026-12-01:

| Passage | File | Licence | SHA-256 of the download |
|---|---|---|---|
| code | <https://raw.githubusercontent.com/python/cpython/v3.12.0/Lib/sched.py> | [PSF-2.0](https://github.com/python/cpython/blob/v3.12.0/LICENSE) | `edfb309483d7cb05e06ad86d1fdeb819629f71402dc6710a1bec36c7afcaac50` |
| mathematics | <https://arxiv.org/e-print/2105.12155v1> (`Zeilberger.tex`, SHA-256 `542b12c430c91f98618fc9472bff691b96eacafca46480fb52ec3533b83755f8`) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `bd4d167839e43eefa10af2f33e34a494ebb612f10bba3523d166e0e195ac5251` |
| non-English | <https://gutenberg.pglaf.org/1/9/8/1982/1982-0.txt> (ebook 1982) | Public domain | `12532889cd70438c5e9e2485139045b05f7417444722335012b9e6b5c5d208f6` |

- `code.txt`: verbatim copy of `Lib/sched.py` from CPython `v3.12.0`, unchanged.
- `mathematics.txt`: Section 1 of `Zeilberger.tex` from [arXiv:2105.12155v1](https://arxiv.org/abs/2105.12155v1) by Michael Wallner (licensed under CC BY 4.0), taken verbatim from `\section{Introduction}` through `\end{remark}` with LF line endings and a trailing newline.
- `non_english.txt`: the first eight whole paragraphs of *Rashōmon* (羅生門) by Akutagawa Ryūnosuke (starting from `　或日の暮方の事である。`, ending at `その梯子の一番下の段へふみかけた。`), from Project Gutenberg's plain-text ebook 1982 on pglaf.org. The hard-wrapped lines of each paragraph are joined without inserting spaces (Japanese uses no spaces between words), and paragraphs are separated by a blank line. Nothing else is changed, so the original orthography and parenthetical furigana remain.
