# Where the passages come from

All three texts are in the public domain. They were downloaded anonymously on 2026-11-30.

| Passage | Tokens | Work | SHA-256 of the passage |
|---|---|---|---|
| `layer_parity.txt` | 339 | Abraham Lincoln, Gettysburg Address (1863), the Bliss copy | `809838efd41698422636fb2df8bebe2a7e8c29a3baf109b3bdceed6812266903` |
| `perplexity_short.txt` | 1,074 | Charles Darwin, *On the Origin of Species* (1859), Introduction | `3e26a5ea722a381a3246ec8787333c09526632a1e3ca050fb0b668c0e55d380d` |
| `perplexity_long.txt` | 12,529 | Henry David Thoreau, *Walden* (1854), "Economy" | `c43a0769418e838d6ad6b22ea34bc80c4a21debfed9b945c6e68bc4d32167bf5` |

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
