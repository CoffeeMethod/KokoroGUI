# Security

## Supported versions

Only the latest 4.x release gets fixes. 3.x is unsupported.

## Reporting

Use the "Report a vulnerability" button on the repository's Security tab (GitHub private
vulnerability reporting). Don't open a public issue for anything you think is exploitable. You
should hear back within a week.

## What counts

KokoroGUI is a desktop app that reads files you give it. The parts worth a second look:

- `.tbaw` project bundles are zip files from anywhere. `kokoro_gui/qt/project.py` refuses
  absolute, drive-relative, `..` and symlink entries before extracting, and refuses a bundle
  carrying a `.pt` voice file unless `torch >= 2.6`. A way past either of those is a bug we want
  to hear about.
- `.kgshare` files (shared characters and FX) are zip files from anywhere too, in their own format.
  `kokoro_gui/daw/share.py` refuses absolute, drive-relative, `..`, symlink, encrypted and repeated
  entries, caps the entry count, each entry's size and the total, ignores entry names it doesn't
  know, names every file it writes from a checked name, and refuses a `.pt` unless `torch >= 2.6`.
  A way past any of those is a bug we want to hear about.
- Voice, preset, mix and reference names come from the GUI and end up in file paths. Every
  resolver sanitizes with `os.path.basename()`. A name that escapes its directory is a bug.
- Text input: `.txt`, `.pdf` (`pypdf`) and `.epub` (`ebooklib` + BeautifulSoup) go through
  `kokoro_gui/engine/text_extraction.py`.
- Every Python dependency, and what it installs in turn, is pinned in `requirements-lock.txt` to a version
  that was at least 30 days old, so a hijacked release has time to be found first. LuxTTS has its own lock.
  Pokka is the exception: it is optional, pinned by hand, and its releases are newer than that.
- Models download from Hugging Face on first use, as data. The code that runs Audio8 is in this
  repository (`kokoro_gui/vendor/arktts/`, `kokoro_gui/engine/audio8_asr.py`), and nothing loads
  with `trust_remote_code`. The two Audio8 models come from a pinned commit.

Out of scope: anything that needs the attacker to already run code as your user, and denial of
service by feeding the app an enormous document.
